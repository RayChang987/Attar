"""DEF write-back: a Design written into its source DEF's frame (fact 'def_frame').

The frame is everything of the source DEF but the components Attar may move and the signal nets, kept verbatim
(header, die, rows, tracks, IO pins with their shapes, PDN, blockages, fixed macros, ...). What an engine changed of
the floorplan (IO pins, die, rows, macros) is stamped onto the frame first; then every component Attar owns and every
signal net are written from the IR. Design.export, Design.pin_layers call these."""
import gzip
import os
import tempfile

import numpy as np
import torch

from . import st
from .deffile import ORIENTS, comp_statement, net_statements, write_def, write_framed
from .distill import ASIDE, FIXED, MACRO, N_REMOVED, REMOVED, TERMINAL


def export(d, out_def):
    """Write d as a DEF: the source DEF's frame with the design written into it from the IR: every component Attar
    owns (PLACED where placed, FIXED where an engine fixed it, UNPLACED otherwise or when set aside) and every signal
    net (connectivity; any wiring of the source is dropped: it is stale once cells move). Needs the facts netlist,
    cell_library and def_frame (LEF/DEF sources). Returns counts of what was written."""
    d.require('export')
    with gzip.open(os.path.join(d.path, 'frame.def.gz'), 'rt') as f:
        frame = f.read()
    dbu = d.dbu
    xy = torch.round(d.pos * dbu).to(torch.int64).cpu().numpy()
    o = d.orient.cpu().numpy(); fl = d.flags.cpu().numpy(); placed = d.placed.cpu().numpy()
    a = d.raw; names = d.names; cells = names['cells']
    raw_fl = a['c_flags']
    owned = np.nonzero((raw_fl & (FIXED | TERMINAL | REMOVED)) == 0)[0].tolist()   # appended cells too; not removed
    # what an engine changed of the floorplan goes onto the frame first (IO pins, die, rows, fixed macros)
    site = next((ln.split()[2] for ln in frame.splitlines() if ln.startswith('ROW ')), 'core')
    comps, pins, die, rows = floorplan_changes(d, dbu, d.tracks(), site)
    owned_names = {cells[i] for i in owned}
    comps = {k: v for k, v in comps.items() if k not in owned_names}   # owned macros are written below anyway
    done = {'pins': 0, 'die': 0, 'rows': 0, 'tracks': 0}
    if comps or pins or die is not None or rows is not None:
        with tempfile.TemporaryDirectory() as t:
            with open(os.path.join(t, 'in.def'), 'w') as fo:
                fo.write(frame)
            done = write_def(os.path.join(t, 'in.def'), os.path.join(t, 'out.def'), comps=comps, pins=pins, die=die,
                             rows=rows)
            with open(os.path.join(t, 'out.def')) as fi:
                frame = fi.read()
    written = net_names(d, frame)
    frame = _port_nets(frame, d, written)
    frame = _drop_removed(frame, d)
    ca = names.get('cell_attrs') or {'default': '', 'except': {}}
    na = names.get('net_attrs') or {'default': '', 'except': {}}
    masters = names['masters']; cm = a['c_master']
    lines = []
    xs, ys, ol, fll, pl, cml = (xy[:, 0].tolist(), xy[:, 1].tolist(), o.tolist(), fl.tolist(), placed.tolist(),
                                cm.tolist())                 # Python lists: no numpy scalar per component
    exc, dflt = ca['except'], ca['default']
    for i in owned:
        if fll[i] & ASIDE or not pl[i]:
            state = 'UNPLACED'
        else:
            state = 'FIXED' if fll[i] & FIXED else 'PLACED'
        lines.append(comp_statement(cells[i], masters[cml[i]], state, xs[i], ys[i], ORIENTS[ol[i]],
                                    exc.get(str(i), dflt)))
    mpin_flat = [p for ms in names['master_pins'] for p in ms]
    is_term = (raw_fl & TERMINAL) != 0
    nets = net_statements(written, a['n_ptr'], a['p_cell'], a['p_mpin'], cells, is_term, mpin_flat,
                          lambda k: na['except'].get(str(k), na['default']), skip=(a['n_flags'] & N_REMOVED) != 0)
    n = write_framed(frame, out_def, lines, nets)
    done.update({'components': sum(1 for ln in lines if '+ UNPLACED' not in ln), 'nets': n['NETS']})
    return done


def _drop_removed(frame, d):
    """The frame without the connections of cells a netlist edit removed (attar.netlist): a source may list every
    component's power pins in SPECIALNETS ('( inst VDD )'), and a DEF reader rejects a component that is not defined.
    Unchanged otherwise."""
    import re
    gone = np.nonzero(d.raw['c_flags'] & REMOVED)[0]
    if not len(gone):
        return frame
    names = {d.names['cells'][int(c)] for c in gone}
    conn = re.compile(r'\(\s*(\S+)\s+\S+\s*\)\s?')
    lines = frame.splitlines(True)
    sec = False
    for i, ln in enumerate(lines):
        t = ln.split()
        if t[:1] == ['SPECIALNETS']:
            sec = True
        elif t[:2] == ['END', 'SPECIALNETS']:
            break
        elif sec and '(' in ln:
            new = conn.sub(lambda m: '' if m.group(1) in names else m.group(0), ln)
            if new != ln:
                lines[i] = new if new.strip() else ''
    return ''.join(lines)


def _port_lines(lines):
    """(line index, port, net) of each IO pin's '+ NET' statement in a DEF's PINS section (special nets left out)."""
    sec = False
    for i, ln in enumerate(lines):
        t = ln.split()
        if t[:1] == ['PINS']:
            sec = True
        elif t[:2] == ['END', 'PINS']:
            break
        elif sec and t[:1] == ['-'] and len(t) > 4 and t[2:4] == ['+', 'NET'] and '+ SPECIAL' not in ln:
            yield i, t[1], t[4]


def _ports(d):
    """(port name, its net's index) of every IO pin."""
    a, cells = d.raw, d.names['cells']
    q = np.nonzero((a['c_flags'][a['p_cell']] & TERMINAL) != 0)[0]
    net = np.searchsorted(a['n_ptr'], q, side='right') - 1
    return [(cells[c], k) for c, k in zip(a['p_cell'][q].tolist(), net.tolist())]


def net_names(d, frame=None):
    """The net names a DEF of d is written with: the design's own, but a net a netlist edit moved an IO pin to (a buffer in
    front of an output port, say) takes the port's name, and the net that had it takes the other's. In Verilog a port is
    the net of its name: an internal net left with it would be merged with the port's net. A net that already has the
    name of one of its ports keeps it, and so do the nets of ports that are where the source DEF has them. frame: the
    source DEF's frame (default: read when needed)."""
    names, ports = d.names['nets'], _ports(d)
    ports = [(p, k) for p, k in ports if not d.raw['n_flags'][k] & N_REMOVED]
    if all(p == names[k] for p, k in ports):
        return names
    if frame is None:
        path = os.path.join(d.path, 'frame.def.gz')
        if not os.path.exists(path):
            return names
        with gzip.open(path, 'rt') as f:                        # (read up to the end of its PINS)
            source = {p: n for _, p, n in _port_lines(f)}
    else:
        source = {p: n for _, p, n in _port_lines(frame.splitlines())}
    moved = [(p, k) for p, k in ports if p != names[k] and source.get(p, names[k]) != names[k]]
    if not moved:
        return names
    on = {}
    for p, k in ports:
        on.setdefault(k, set()).add(p)
    names = list(names)
    at = {names[k]: k for k in np.nonzero((d.raw['n_flags'] & N_REMOVED) == 0)[0].tolist()}
    for p, k in moved:
        if names[k] in on[k]:
            continue
        old, j = names[k], at.get(p)
        names[k] = p; at[p] = k
        del at[old]
        if j is not None:
            names[j] = old; at[old] = j
    return names


def _port_nets(frame, d, nets):
    """The frame with each IO pin's '+ NET' (PINS) naming the net the IR has it on (nets: net_names): a netlist edit
    (attar.netlist) may move a port to another net, and a DEF reader connects a port by its PINS statement. Unchanged
    lines otherwise."""
    net_of = {p: nets[k] for p, k in _ports(d)}
    lines = frame.splitlines(True)
    changed = False
    for i, port, net in _port_lines(lines):
        new = net_of.get(port, net)
        if new != net:
            at = '+ NET %s ' % net if '+ NET %s ' % net in lines[i] else '+ NET %s' % net
            lines[i] = lines[i].replace(at, '+ NET ' + new + at[6 + len(net):], 1)
            changed = True
    return ''.join(lines) if changed else frame


def floorplan_changes(d, dbu, tracks, site):
    """What an engine changed of the floorplan, as write_def arguments: macros {name: (x, y, orient, 'FIXED')}, IO
    pins with their shapes, die and rows (None when unchanged)."""
    xy = torch.round(d.pos * dbu).to(torch.int64).cpu().numpy()
    o = d.orient.cpu().numpy(); fl = d.flags.cpu().numpy(); cells = d.names['cells']
    comps = {}
    if str(d.facts.get('floorplan.macros', '')).startswith('naive'):     # only what an engine changed
        comps = {cells[i]: (int(xy[i, 0]), int(xy[i, 1]), ORIENTS[o[i]], 'FIXED') for i in np.nonzero((fl & MACRO) != 0)[0]}
    pins = {}
    if str(d.facts.get('floorplan.io', '')).startswith('naive') and d.io is not None and len(d.io):
        pins = pin_shapes(d, xy, dbu, tracks)
    die = rows = None
    if str(d.facts.get('floorplan.die', '')).startswith('naive'):
        die = [int(round(v * dbu)) for v in d.die_box[0].tolist()]
        r_xy = torch.round(d.row_xy * dbu).long().tolist(); sw = torch.round(d.row_site_w * dbu).long().tolist()
        rows = [('ROW_%d' % k, site, r_xy[k][0], r_xy[k][1], ORIENTS[int(d.row_orient[k])], int(d.row_sites[k]), sw[k])
                for k in range(len(r_xy))]
    return comps, pins, die, rows


def pin_layers(d):
    """(horizontal, vertical) layer for IO pins: ORFS's IO_PLACER_H/V when known (asap7: M4, M5), else the first
    horizontal layer above the third and the first vertical one above it, from the tech profile. A stack too short
    for that (the ICCAD 2015 superblue LEFs: metal1-4) takes its highest horizontal layer with a vertical one above."""
    if d.manifest.get('orfs', {}).get('platform') == 'asap7':
        return 'M4', 'M5'
    tp, _ = st.load(os.path.join(d.path, 'tech_profile.safetensors'))
    names = d.names['layers']; dr = tp['layer_dir']
    pairs = [(h, next((v for v in range(h + 1, len(names)) if dr[v] == 1), None))
             for h in range(len(names)) if dr[h] == 0]
    pairs = [(h, v) for h, v in pairs if v is not None]
    if not pairs:
        raise ValueError('%s: no horizontal routing layer with a vertical one above it' % d.path)
    h, v = next(((h, v) for h, v in pairs if h >= 3), pairs[-1])
    return names[h], names[v]


def pin_shapes(d, xy, dbu, tracks):
    """IO pins as DEF pins, as ORFS's place_pins makes them: on the nearest die edge, a shape on the vertical layer
    (bottom, top) or horizontal layer (left, right), half of it inside the die, centered on a track of that layer
    (tracks: {(axis, layer): (start, step)} in DBU), at least 2 tracks from the next pin on the same edge."""
    tp, _ = st.load(os.path.join(d.path, 'tech_profile.safetensors'))
    names = d.names['layers']
    h, v = pin_layers(d)
    width = {n: int(tp['layer_width'][i]) for i, n in enumerate(names)}
    die = [int(round(t * dbu)) for t in d.die_box[0].tolist()]
    cells = d.names['cells']
    sides = {0: [], 1: [], 2: [], 3: []}
    for i in d.io.tolist():
        x, y = int(xy[i, 0]), int(xy[i, 1])
        sides[int(np.argmin([y - die[1], die[2] - x, die[3] - y, x - die[0]]))].append((i, x, y))
    out = {}
    for side, pins in sides.items():
        layer = v if side in (0, 2) else h
        axis = 'X' if side in (0, 2) else 'Y'
        start, step = tracks.get((axis, layer), (0, 1))
        lo, hi = (die[0], die[2]) if axis == 'X' else (die[1], die[3])
        wd = max(2, width.get(layer, 20)); wd -= wd % 2
        ln = 2 * ((7 * wd // 2) // 2)
        along = sorted(((x if axis == 'X' else y), i) for i, x, y in pins)
        k_lo = -(-(lo + step - start) // step); k_hi = (hi - step - start) // step   # tracks inside the edge
        last = None
        for u, i in along:
            k = min(max(round((u - start) / step), k_lo), k_hi)
            if last is not None and k < last + 2:
                k = last + 2                 # ORFS place_pins' default minimum distance: 2 tracks
            last = k
            c = start + k * step
            if side == 0:
                p = (c, die[1] + ln // 2, (-wd // 2, -ln // 2, wd // 2, ln // 2))
            elif side == 2:
                p = (c, die[3] - ln // 2, (-wd // 2, -ln // 2, wd // 2, ln // 2))
            elif side == 1:
                p = (die[2] - ln // 2, c, (-ln // 2, -wd // 2, ln // 2, wd // 2))
            else:
                p = (die[0] + ln // 2, c, (-ln // 2, -wd // 2, ln // 2, wd // 2))
            out[cells[i]] = (p[0], p[1], 'N', layer, p[2])
    return out
