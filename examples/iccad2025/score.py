#!/usr/bin/env python3
"""Score a solution of ICCAD 2025 CAD contest problem C (a timing and power ECO of a placed design) with Attar.

A solution is <dir>/<design>.sol.changelist (size_cell, insert_buffer) and <dir>/<design>.sol.def (the placement). It is
replayed on a fresh load of the design (after_fp/iccad2025/<design> in the zoo), timed with the SDC's propagated clocks,
and compared with the design as given:

  P = TNS_impr + Power_impr + WL_impr       each relative to the design as given, better is positive
  D = mean over the original movable cells of |dx| / site width + |dy| / row height
  S30 = 1000 P - 50 D - 30 R

Contest rules followed (problem statement of 2025-09-03 and its FAQ): commands run top to bottom, a later one overrides an
earlier one, an illegal one is skipped, and size_cell may only name a cell of the original netlist. What the organisers
never published: the weights of P (1 each here), the solution scores are normalised to (none here), and the reference of
the runtime term (R = 0 here). So S30 ranks solutions; it is not the official score.

Two things the contest does not score are reported too: legality (a solution with more illegal cells than the design as
given is refused by flow.py) and hold slack.

usage: score.py <design> <dir> [--device cpu|cuda] [--json out]
       score.py <design> --changelist f --def f"""
import argparse
import json
import os
import re
import time

import torch

import attar
from attar.algo.opt import measure
from attar.io.distill import N_CLOCK
from attar.netlist import D_OUT, _single_input, mark_clock_nets

DESIGNS = ['ac97_top', 'aes', 'aes_cipher_top', 'ariane', 'des', 'des3', 'fpu', 'mc_top', 'mempool_tile_wrap',
           'netcard_fast', 'NV_NVDLA_partition_c', 'pci_bridge32', 'tv80s']


def load(design, device=None):
    return attar.load('after_fp/iccad2025/' + design, device or ('cuda' if torch.cuda.is_available() else 'cpu'))


def files(directory, design):
    """The two files of a solution."""
    return tuple(os.path.join(directory, design + e) for e in ('.sol.changelist', '.sol.def'))


# -- the changelist ----------------------------------------------------------------------------------------------------
def parse_changelist(text):
    """Its commands in order: ('size_cell', cell, master), ('insert_buffer', loads, master, [cell], [net]),
    ('inverter_pair', loads, master, [cells], [nets]), or ('bad', line) for a line that is none of them."""
    cmds = []
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line.count('{') != line.count('}'):
            cmds.append(('bad', line))
            continue
        t = [(a.split() if b == '' else b) for a, b in re.findall(r'\{([^}]*)\}|(\S+)', line)]
        many = lambda x: x if isinstance(x, list) else [x]  # noqa: E731
        if t[0] == 'size_cell' and len(t) == 3 and not any(isinstance(x, list) for x in t):
            cmds.append(tuple(t))
        elif t[0] == 'insert_buffer' and len(t) in (5, 6) and t[1] == '-inverter_pairs':
            cmds.append(('inverter_pair', many(t[2]), t[3], many(t[4]), many(t[5]) if len(t) == 6 else []))
        elif t[0] == 'insert_buffer' and len(t) == 5 and isinstance(t[2], str):
            cmds.append(('insert_buffer', many(t[1]), t[2], many(t[3]), many(t[4])))
        else:
            cmds.append(('bad', line))
    return cmds


def _insert(d, e, cmd):
    """One insert command into the edit e: (the net it splits, its new nets). ValueError, KeyError or IndexError when it is
    illegal."""
    kind, loads, master, cells, nets = cmd
    pins, pair = _single_input(d, master), kind == 'inverter_pair'
    if pins is None or bool(pins[2]) != pair or len(cells) != 1 + pair or len(nets) not in ((0, 2) if pair else (1, )):
        raise ValueError('%s: not a command with this master' % kind)
    at = [e.pin(p) for p in loads]
    on = {e._pin_net(p) for p in at}
    if len(on) != 1 or any(e._pin_dir(p) == D_OUT for p in at):
        raise ValueError('not the loads of one net')
    source = net = on.pop()
    made = []
    xy = (d.pin_pos()[torch.as_tensor(at, device=d.device)].mean(0) - e._master_size(master) / 2).tolist()
    for k, name in enumerate(cells):                                    # (the DEF places it later)
        c = e.add_cell(master, xy, name=name)
        new = e.add_net(nets[k] if nets else None)
        e.connect(c, pins[0], net)
        e.connect(c, pins[1], new)
        made.append(new)
        net = new
    e.move(at, net)
    return source, made


def apply_changelist(d, cmds):
    """Apply parsed commands to the design as given, in order. Consecutive resizes share one d.resize and consecutive
    inserts one netlist edit; when an insert is illegal, its group is applied again one by one and that one is skipped.
    Returns {'resized', 'inserted' (cells), 'inserts': the insert commands applied, 'skipped': [(why, command)]}."""
    st = {'resized': 0, 'inserted': 0, 'inserts': [], 'skipped': []}
    original = {name: c for c, name in enumerate(d.names['cells'])}
    plain = {name.replace('\\', ''): c for name, c in original.items()}
    classes, sizes, group, fresh = {}, {}, [], set()

    def same_class(old, new):
        if old not in classes:
            from attar.eval.timing.sizing import lib_cell
            L, _ = lib_cell(d, old)
            classes[old] = set((L.class_of(old) if L is not None else None) or [old])
        return new in classes[old]

    def resize():
        ch = [(c, m) for c, m in sizes.items() if d.names['masters'][int(d.raw['c_master'][c])] != m]
        if ch:
            d.resize([c for c, _ in ch], [m for _, m in ch], check=False)
        st['resized'] += len(ch)
        sizes.clear()

    def insert(cmds):
        try:
            with d.edit() as e:
                split = [_insert(d, e, cmd) for cmd in cmds]
            # behind a buffer on a net marked USE CLOCK the new net is marked too, as the engines do: the timer looks at it
            clock = set()
            for net, new in split:
                if net in clock or d.raw['n_flags'][net] & N_CLOCK:
                    clock.update(new)
            mark_clock_nets(d, sorted(clock))
            st['inserted'] += sum(len(cmd[3]) for cmd in cmds)
            st['inserts'] += cmds
        except (KeyError, ValueError, IndexError) as why:
            if len(cmds) == 1:
                st['skipped'].append((str(why), cmds[0]))
            else:
                for cmd in cmds:
                    insert([cmd])

    def flush():
        if group:
            insert(list(group))
        group.clear()
        fresh.clear()

    for cmd in cmds:
        if cmd[0] == 'bad':
            st['skipped'].append(('not a command', cmd))
        elif cmd[0] == 'size_cell':
            flush()
            _, name, master = cmd
            c = original.get(name, plain.get(name.replace('\\', '')))
            if c is None or d.raw['c_master'][c] < 0:                   # (a port has a name there too, but no master)
                st['skipped'].append(('not a cell of the original netlist', cmd))
            elif not same_class(sizes.get(c) or d.names['masters'][int(d.raw['c_master'][c])], master):
                st['skipped'].append(('not an equivalent master', cmd))
            else:
                sizes[c] = master
        else:
            resize()
            if any(p.rpartition('/')[0] in fresh for p in cmd[1]):      # (it names a pin that this edit would make)
                flush()
            group.append(cmd)
            fresh.update(cmd[3])
    flush()
    resize()
    return st


def read_solution(d, changelist, sol_def):
    """The design as given, with a solution's files applied: (the insert commands applied, the stats of apply_changelist)."""
    cmds = parse_changelist(open(changelist).read())
    st = apply_changelist(d, cmds)
    if sol_def:
        d.read_placement(sol_def)
    return st['inserts'], st


def write_solution(d, inserts, original, directory, design):
    """Write d as a solution. inserts: the insert commands that made its new cells, in order; original: the names of the
    masters of the cells of the design as given (masters(d) before the first change). A new cell gets its present master in
    its insert command, since size_cell must not name it; the two inverters of a pair must have the same one."""
    os.makedirs(directory, exist_ok=True)
    changelist, sol_def = files(directory, design)
    now, index = masters(d), {name: c for c, name in enumerate(d.names['cells'])}
    with open(changelist, 'w') as f:
        for kind, loads, _, cells, nets in inserts:
            if len({now[index[c]] for c in cells}) > 1:
                raise ValueError('the inverters %s have two masters, their insert command takes one' % ' and '.join(cells))
            wrap = (lambda x: '{%s}' % ' '.join(x)) if kind == 'inverter_pair' else (lambda x: x[0])
            f.write('insert_buffer %s{%s} %s %s %s\n' % ('-inverter_pairs ' if kind == 'inverter_pair' else '', ' '.join(loads),
                                                        now[index[cells[0]]], wrap(cells), wrap(nets)))
        for c, old in enumerate(original):
            if now[c] != old:
                f.write('size_cell %s %s\n' % (d.names['cells'][c], now[c]))
    d.export(sol_def)


def masters(d):
    """The master's name of every cell."""
    names = d.names['masters']
    return [names[int(m)] if m >= 0 else None for m in d.raw['c_master']]


# -- metrics and score -------------------------------------------------------------------------------------------------
def metrics(d, start=None):
    """What the contest scores, and max slew / capacitance violations, hold slack and the cells that break a placement
    rule ('illegal', by rule). start: the positions of the design as given, for the displacement D."""
    res, _, m = measure(d)
    v = res.drv().summary()
    m = dict(m, slew_viol=int(v['max_slew_violations']), cap_viol=int(v['max_capacitance_violations']), ths=float(res.ths),
             whs=float(res.whs), illegal=illegal(d), D=0.0, moved=0)
    if start is not None:
        cells = torch.nonzero(d.movable[:len(start)]).flatten()
        off = (d.pos[cells].double() - start[cells].double()).abs()
        m['D'] = float((off[:, 0] / float(d.row_site_w.min()) + off[:, 1] / float(d.row_h.min())).mean())
        m['moved'] = int((off.sum(1) > 1e-6).sum())
    return m


def illegal(d):
    """{rule: how many cells break it} (attar.Evaluator.legality)."""
    return {k: v for k, v in attar.Evaluator(d).legality().items() if type(v) is int and k != 'cells'}


def more_illegal(m, base):
    """The rules that more cells break in m than in base: {rule: (before, after)}."""
    return {k: (base['illegal'].get(k, 0), v) for k, v in m['illegal'].items() if v > base['illegal'].get(k, 0)}


def score(m, base, R=0.0):
    rel = lambda k: (base[k] - m[k]) / abs(base[k]) if base[k] else 0.0  # noqa: E731
    s = {'tns_impr': -rel('tns'), 'power_impr': rel('power'), 'wl_impr': rel('hpwl'), 'D': m['D'], 'R': R}
    s['S30'] = 1000 * (s['tns_impr'] + s['power_impr'] + s['wl_impr']) - 50 * s['D'] - 30 * R
    return s


def evaluate(design, changelist, sol_def, device=None):
    """Everything about a solution, from its files: {'S30', 'score', 'base', 'solution', 'more_illegal', 'applied'}."""
    d = load(design, device)
    base, start = metrics(d), d.pos.detach().clone()
    _, st = read_solution(d, changelist, sol_def)
    m = metrics(d, start)
    s = score(m, base)
    return {'design': design, 'S30': s['S30'], 'score': s, 'base': base, 'solution': m, 'more_illegal': more_illegal(m, base),
            'applied': {'resized': st['resized'], 'inserted': st['inserted'], 'skipped': len(st['skipped']),
                        'why': sorted({w for w, _ in st['skipped']})}}


def report(r):
    b, m, s = r['base'], r['solution'], r['score']
    line = '%-9s TNS %.1f  WNS %.2f ps  power %.6e W  HPWL %.1f um  slew / cap violations %d / %d  hold TNS %.1f  WNS %.2f ps'
    for tag, x in (('as given', b), ('solution', m)):
        print(line % (tag, x['tns'], x['wns'], x['power'], x['hpwl'], x['slew_viol'], x['cap_viol'], x['ths'], x['whs']))
    print('%(inserted)d cells inserted, %(resized)d resized, %(skipped)d commands skipped' % r['applied'], *r['applied']['why'],
          ' %d cells moved' % m['moved'])
    print('TNS_impr %+.4f  Power_impr %+.4f  WL_impr %+.4f  D %.4f' % (s['tns_impr'], s['power_impr'], s['wl_impr'], s['D']))
    print('S30 %.2f' % r['S30'])
    if r['more_illegal']:
        print('ILLEGAL: more cells than in the design as given break a rule (before, after):', r['more_illegal'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('design', choices=DESIGNS)
    ap.add_argument('dir', nargs='?', help='where <design>.sol.changelist and <design>.sol.def are')
    ap.add_argument('--changelist')
    ap.add_argument('--def', dest='sol_def')
    ap.add_argument('--device')
    ap.add_argument('--json', help='write everything here')
    a = ap.parse_args()
    changelist, sol_def = files(a.dir, a.design) if a.dir else (a.changelist, a.sol_def)
    if not changelist:
        ap.error('a directory or --changelist')
    t = time.time()
    r = evaluate(a.design, changelist, sol_def, a.device)
    report(r)
    print('%.1f s' % (time.time() - t))
    if a.json:
        json.dump(r, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
