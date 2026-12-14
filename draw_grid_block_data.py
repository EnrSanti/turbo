#!/usr/bin/env python3
"""Reference image: UnifiedData (managed memory) + GridData / BlockData (global memory),
before (Turbo v1.2.8) vs after (restart branch). Usage: draw_grid_block_data.py OUT.svg"""
import sys
from html import escape

LH = 15          # line height
FS = 11.5        # font size (fields)
OLD, NEW, STAT = "old", "new", "stat"
COL = {OLD: ("#ffffff", "#333333"), NEW: ("#d9f2d9", "#145214"), STAT: ("#ececec", "#6b6b6b")}
FLOW = "#b35900"   # colour of the numbered copy flows

# A field line is "text" or ("text", "badges"): badges = flow numbers that write this field.
GRID_OLD = [
    "blocks : vector<BlockData>[B]",
    "next_subproblem : atomic size_t",
    "appx_best_bound : atomic UB",
    "print_lock : binary_semaphore",
    "has_eps_strategy : bool",
    ("search_strategies : vector<Strategy>", "3"),
    ("obj_var : AVar", "3"),
]
GRID_NEW = [
    "enr_restart_enabled : bool",
    "enr_restart_threshold : int  (1 or ⌈P·B/100⌉)",
    "enr_restart_target : size_t  (subfactor·B)",
    "enr_items_per_block : int  (= 1024)",
    "enr_items : vector<EnrFrontierItem>[B·1024]",
    "enr_restart_flag : atomic int",
    "enr_idle_blocks : atomic int",
    "enr_n_items[2] : atomic int",
    "enr_host_stop : bool",
]
GRID_STAT = [
    "enr_raise_ns, enr_kernel_start_ns",
    "enr_pending_drain_ns, enr_pending_raise_ns",
    "enr_st_restarts, enr_st_items_{sum,max,last}",
    "enr_st_subproblems_sum, enr_st_s_max",
    "enr_st_truncated (atomic), enr_st_drain_{sum,max}",
    "enr_st_first_ns, enr_st_last_ns",
]
def block_old(after):
    return [
        ("root_store : VStore  (subproblem root)", "1"),
        ("best_store : VStore", "1"),
        ("store : IStore  (shared or global pool)", "1 4 6" if after else "1 4"),
        ("iprop : IProp   (shared or global pool)", "2"),
        "stats : Statistics",
        "subproblem_idx : size_t",
        "best_bound : atomic UB",
        "current_strategy, next_unassigned_var",
        "snapshot_root_strategy,",
        "   snapshot_next_unassigned_var",
        "decisions : vector<LightBranch>[5000]",
        "depth : int",
        "timer, dive_timer, start_time",
    ]
BLOCK_NEW = [
    ("enr_snap_store : VStore  (copy of root_store)", "1 7"),
    ("enr_snap_dec : vector<LightBranch>[5000]", "7"),
    ("enr_snap_root_strategy : int", "7"),
]
BLOCK_STAT = [
    "enr_after_restore, enr_in_tree : bool",
    "enr_restore_ns, enr_restore_path, enr_restore_start",
    "enr_ph_t  (phase chain)",
    "enr_wait_from[256], enr_wait_to[256]",
    "enr_n_waits, enr_wait_ns, enr_wait_begin",
    "stats : + enr_* counters (statistics.hpp)",
]
UNIFIED_L = [
    ("root : GridCP", None),
    ("  .store : VStore  — the variables (after preprocessing)", None),
    ("  .iprop : PIR     — the constraints (propagator bytecodes)", None),
    ("  .split : strategies,  .minimize_obj_var", None),
]
UNIFIED_R = [
    ("  .config, .stats, .best, .bab ...", "5"),
    ("stop : atomic_flag  (timeout / CTRL-C from the CPU)", None),
    ("mem_config : MemoryConfig  (shared / global pools)", None),
]
FLOWS_OLD = [
    ("1", "root.store → root_store, best_store, store: copy, once, in BlockData::allocate()"),
    ("2", "root.iprop → iprop: deep copy of the bytecodes, once (each block has its own copy)"),
    ("3", "root.split / minimize_obj_var → search_strategies, obj_var: GridData constructor"),
    ("4", "root.store → store: at EVERY new subproblem (step C), then dive by subproblem_idx"),
    ("5", "reduce_blocks (end): blocks' stats → root.stats, best block's best_store → root.best"),
]
FLOWS_NEW = [
    ("1", "… + enr_snap_store (allocated as a copy, overwritten at the first restart)"),
    ("4", "root.store → store: only in round 0 (before the first restart)"),
    ("6", "round ≥ 1 (C'): blocks[snap].enr_snap_store → store, replay enr_snap_dec[0..k), child c"),
    ("7", "at a restart (S1→S3): root_store → enr_snap_store, decisions → enr_snap_dec"),
]

out = []
def rect(x, y, w, h, fill, stroke="#333", sw=1.2, rx=6, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
def text(x, y, s, size=FS, fill="#222", weight="normal", anchor="start", family="DejaVu Sans Mono, monospace"):
    out.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="{fill}" '
               f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
def badge(x, y, n):
    out.append(f'<circle cx="{x}" cy="{y}" r="7.5" fill="{FLOW}"/>')
    text(x, y + 4, n, size=10.5, fill="white", weight="bold", anchor="middle", family="DejaVu Sans, sans-serif")
def arrow(x1, y1, x2, y2, color=FLOW, dash=None, curve=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = "arrf" if color == FLOW else "arrg"
    path = f"M{x1},{y1} L{x2},{y2}" if curve is None else f"M{x1},{y1} C{curve} {x2},{y2}"
    out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.7"{d} marker-end="url(#{m})"/>')

def fields(x, y, w, groups):
    for kind, lines in groups:
        if not lines:
            continue
        bg, fg = COL[kind]
        h = len(lines) * LH + 6
        rect(x, y, w, h, bg, stroke=bg if kind == OLD else fg, sw=0.8, rx=3, dash="3,2" if kind == STAT else None)
        for i, ln in enumerate(lines):
            s, b = (ln, None) if isinstance(ln, str) else ln
            text(x + 6, y + 14 + i * LH, s, fill=fg)
            if b:
                for j, n in enumerate(reversed(b.split())):
                    badge(x + w - 12 - j * 18, y + 10 + i * LH, n)
        y += h + 4
    return y

def struct_box(x, y, w, title, groups, stack=0):
    h = 28 + sum(len(l) * LH + 10 for _, l in groups if l) + 4
    for i in range(stack, 0, -1):          # the other blocks behind block 0
        rect(x + 10 * i, y - 10 * i, w, h, "#f4f6fb", stroke="#7a86a8")
    rect(x, y, w, h, "#f4f6fb", stroke="#2c3e70", sw=1.6)
    text(x + 10, y + 19, title, size=14, weight="bold", fill="#2c3e70", family="DejaVu Sans, sans-serif")
    fields(x + 8, y + 28, w - 16, groups)
    return h

def panel(x0, y0, title, after):
    W = 880
    text(x0 + W / 2, y0 - 14, title, size=18, weight="bold", anchor="middle", family="DejaVu Sans, sans-serif")
    # --- unified (managed) memory band
    UH = 112
    rect(x0, y0, W, UH, "#f7f3fb", stroke="#6a4c93", sw=2, rx=10, dash="8,4")
    text(x0 + 14, y0 + 22, "UNIFIED (MANAGED) MEMORY — CPU + GPU", size=14, weight="bold", fill="#6a4c93",
         family="DejaVu Sans, sans-serif")
    ux, uy = x0 + 20, y0 + 30
    rect(ux, uy, W - 40, UH - 40, "#ffffff", stroke="#6a4c93", sw=1.4)
    text(ux + 8, uy + 16, "UnifiedData", size=13, weight="bold", fill="#6a4c93", family="DejaVu Sans, sans-serif")
    for col, rows, cx in ((0, UNIFIED_L, ux + 100), (1, UNIFIED_R, ux + 500)):
        for i, (s, b) in enumerate(rows):
            yy = uy + 16 + i * LH + (LH if col == 1 else 0)
            text(cx, yy, s, size=11)
            if b:
                badge(cx - 12, yy - 4, b)
    # --- global memory
    gy0 = y0 + UH + 48
    GH = 585 if after else 330
    rect(x0, gy0, W, GH, "#fbfbf7", stroke="#555", sw=2, rx=10)
    text(x0 + 14, gy0 + 24, "GLOBAL MEMORY", size=15, weight="bold", fill="#555", family="DejaVu Sans, sans-serif")
    gx, gy, gw = x0 + 20, gy0 + 40, 395
    gg = [(OLD, GRID_OLD)] + ([(NEW, GRID_NEW), (STAT, GRID_STAT)] if after else [])
    gh = struct_box(gx, gy, gw, "GridData  (1 per kernel)", gg)
    bx, by, bw = x0 + 455, gy0 + 70, 385
    bg = [(OLD, block_old(after))] + ([(NEW, BLOCK_NEW), (STAT, BLOCK_STAT)] if after else [])
    struct_box(bx, by, bw, "BlockData  block 0", bg, stack=3)
    text(bx + bw + 30, by - 36, "… block B-1", size=12, fill="#7a86a8", anchor="end", family="DejaVu Sans, sans-serif")
    ay = gy + 28 + 14 - 4                  # GridData.blocks -> BlockData stack
    out.append(f'<path d="M{gx + gw - 8},{ay} C{gx + gw + 25},{ay} {bx - 30},{by + 20} {bx},{by + 20}" '
               f'fill="none" stroke="#2c3e70" stroke-width="1.6" marker-end="url(#arr)"/>')
    # --- flows between the bands
    ub = uy + UH - 40
    arrow(gx + 200, ub, gx + 200, gy - 2);  badge(gx + 216, (ub + gy) / 2, "3")
    arrow(bx + 120, ub, bx + 120, by - 32); badge(bx + 136, (ub + by - 32) / 2, "1"); badge(bx + 154, (ub + by - 32) / 2, "2")
    badge(bx + 172, (ub + by - 32) / 2, "4")
    arrow(bx + 300, by - 32, bx + 300, ub + 2); badge(bx + 316, (ub + by - 32) / 2, "5")
    if after:
        ix, iy = gx, gy + gh + 22
        text(ix, iy, "enr_items[ ]  (B·1024 × 8 bytes, compact in [0, n))", size=12, weight="bold", fill=COL[NEW][1])
        cw = 46
        for i in range(8):
            rect(ix + i * cw, iy + 8, cw - 2, 34, COL[NEW][0], stroke=COL[NEW][1], sw=1, rx=2)
            text(ix + i * cw + cw / 2 - 1, iy + 30, "…" if i == 6 else ("n-1" if i == 7 else str(i)),
                 size=11, anchor="middle", fill=COL[NEW][1])
        text(ix, iy + 62, "EnrFrontierItem { int snap; uint k:31; uint c:1; }", size=11.5, fill=COL[NEW][1])
        text(ix, iy + 78, "= open node: path of block snap's snapshot down to", size=11, fill="#555")
        text(ix, iy + 92, "  level k, then child c of decision k", size=11, fill="#555")
        text(ix, iy + 112, "item.snap → BlockData[snap].enr_snap_*", size=11, fill=COL[NEW][1])
        sy = by + 28 + len(block_old(after)) * LH + 10 + 12
        arrow(ix + 8 * cw, iy + 25, bx + 8, sy, color=COL[NEW][1], dash="5,3",
              curve=f"{x0 + 437},{iy + 25} {x0 + 432},{sy}")
    # --- flow legend
    ly = gy0 + GH + 22
    text(x0 + 4, ly, "Copies (numbers on the fields that are written):", size=13, weight="bold",
         family="DejaVu Sans, sans-serif")
    flows = FLOWS_OLD + ([("", "AFTER also:")] + FLOWS_NEW if after else [])
    for i, (n, s) in enumerate(flows):
        yy = ly + 20 + i * 18
        if n:
            badge(x0 + 14, yy - 4, n)
            text(x0 + 30, yy, s, size=11.5)
        else:
            text(x0 + 4, yy, s, size=12, weight="bold", fill=COL[NEW][1], family="DejaVu Sans, sans-serif")
    return ly + 20 + len(flows) * 18

h1 = panel(20, 50, "BEFORE  (Turbo v1.2.8)", after=False)
h2 = panel(940, 50, "AFTER  (restart branch)", after=True)
ly = max(h1, h2) + 20
for i, (kind, label) in enumerate([(OLD, "upstream field (unchanged)"), (NEW, "//ENR CODE  (needed by the restart)"),
                                   (STAT, "//ENR STATS  (statistics only)")]):
    bg, fg = COL[kind]
    rect(40 + i * 330, ly, 26, 16, bg, stroke=fg, sw=1, rx=3, dash="3,2" if kind == STAT else None)
    text(74 + i * 330, ly + 13, label, size=13, fill="#333", family="DejaVu Sans, sans-serif")
H = ly + 35
mk = lambda i, c: (f'<marker id="{i}" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">'
                   f'<path d="M0,0 L10,4 L0,8 z" fill="{c}"/></marker>')
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1840" height="{H}" viewBox="0 0 1840 {H}">',
       '<defs>' + mk("arr", "#2c3e70") + mk("arrg", "#145214") + mk("arrf", FLOW) + '</defs>',
       '<rect width="100%" height="100%" fill="white"/>'] + out + ['</svg>']
open(sys.argv[1], "w").write("\n".join(svg))
