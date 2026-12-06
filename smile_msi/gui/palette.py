"""Command palette (Ctrl+K / ⌘K omnibox) — unified fuzzy jump across SMILE MSI.

Pure Qt + stdlib (no extra dependencies). Rebuilds its index on every open from
the live MainWindow state:
  - Views      (from ``win._view_loc`` + cohort screens → ``win.reveal_view``)
  - Analyses   (ready steps from ``registry.REGISTRY`` → ``AnalysisDialog`` / view)
  - Features   (from ``win.peaks`` → ``win.set_active_mz``; supports numeric m/z)
  - Regions    (from ``win.regions`` → ``win._select_region_by_name``)
  - Commands   (enabled leaf ``QAction``s from ``win.menuBar()`` → ``act.trigger``)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets

from . import common

# Category display order & priority (lower = ranked earlier on ties / short queries)
CATEGORY_ORDER = ("View", "Analysis", "Command", "Region", "Feature")
_CATEGORY_PRIORITY = {cat: i for i, cat in enumerate(CATEGORY_ORDER)}

# Subtle category pill accent colors (dark_bg, dark_fg, light_bg, light_fg)
_CATEGORY_PILL_COLORS = {
    "View":     ("#203a4c", "#7cc4fa", "#e3f2fd", "#1565c0"),
    "Analysis": ("#1f3c2c", "#7ee0a0", "#e6f5eb", "#246b3e"),
    "Command":  ("#332c44", "#c5a6ff", "#f1ebff", "#5c35a8"),
    "Region":   ("#42331f", "#f6c177", "#fff3e0", "#a65b00"),
    "Feature":  ("#3f2634", "#f4a5c7", "#fce8f1", "#9e255d"),
}

_CATEGORY_DEFAULT_ICON = {
    "View": "navigate",
    "Analysis": "analysis",
    "Command": "settings",
    "Region": "pick",
    "Feature": "find",
}

_BOUNDARY_CHARS = frozenset(" -_./:([\\")


def _noop() -> None:
    pass


@dataclass
class Entry:
    """One searchable destination or command in the command palette."""

    label: str
    category: str                       # "View" | "Analysis" | "Feature" | "Region" | "Command"
    detail: str = ""
    shortcut: str = ""
    action: Callable[[], None] = _noop
    icon_name: str = ""
    qicon: QtGui.QIcon | None = None
    mz: float | None = None
    sort_key: float = 0.0


# --------------------------------------------------------------------------- #
# Pure-Python fuzzy matcher + numeric m/z matcher
# --------------------------------------------------------------------------- #

def _is_word_boundary(text: str, idx: int) -> bool:
    if idx <= 0:
        return True
    prev = text[idx - 1]
    curr = text[idx]
    if prev in _BOUNDARY_CHARS:
        return True
    # CamelCase boundary (lower -> upper)
    if prev.islower() and curr.isupper():
        return True
    return False


def fuzzy_score(query: str, text: str) -> float | None:
    """Score how well ``query`` matches ``text`` in ``(0.0, 1.0]``, or ``None``.

    Ranking priority:
      1. Exact match (1.0)
      2. Exact prefix match (0.90–0.99)
      3. Exact substring at a word boundary (0.80–0.88)
      4. Exact substring anywhere (0.68–0.76)
      5. Ordered subsequence with bonuses for word boundaries, contiguity, and
         start-at-0 (0.05–0.65)
    """
    if not text:
        return None
    q = query.strip().lower()
    if not q:
        return 1.0
    t_low = text.lower()
    qlen = len(q)
    tlen = len(t_low)
    if qlen > tlen:
        return None

    # 1. Exact match
    if t_low == q:
        return 1.0

    len_ratio = qlen / tlen

    # 2. Exact prefix
    if t_low.startswith(q):
        return 0.90 + 0.09 * len_ratio

    # 3 & 4. Contiguous substring (preferring word-boundary occurrences)
    sub_idx = t_low.find(q)
    if sub_idx != -1:
        # Check if any occurrence begins on a word boundary
        best_boundary = False
        pos = sub_idx
        while pos != -1:
            if _is_word_boundary(text, pos):
                best_boundary = True
                break
            pos = t_low.find(q, pos + 1)
        if best_boundary:
            return 0.80 + 0.08 * len_ratio
        return 0.68 + 0.08 * len_ratio

    # 5. Subsequence match (greedy preferring word-boundary positions)
    matched: list[int] = []
    start = 0
    for ch in q:
        # Look for a word-boundary match first when reasonable
        first_hit = t_low.find(ch, start)
        if first_hit == -1:
            return None
        chosen = first_hit
        # If the first hit isn't a word boundary, see if there's a boundary hit
        # that still leaves room for the rest of the query.
        if not _is_word_boundary(text, first_hit):
            rem = qlen - len(matched) - 1
            scan = t_low.find(ch, first_hit + 1)
            while scan != -1 and (tlen - scan - 1) >= rem:
                if _is_word_boundary(text, scan):
                    # Verify remaining chars still match after this boundary
                    ok = True
                    probe = scan + 1
                    for rch in q[len(matched) + 1:]:
                        probe = t_low.find(rch, probe)
                        if probe == -1:
                            ok = False
                            break
                        probe += 1
                    if ok:
                        chosen = scan
                        break
                scan = t_low.find(ch, scan + 1)
        matched.append(chosen)
        start = chosen + 1

    # Score subsequence quality
    boundary_hits = sum(1 for i in matched if _is_word_boundary(text, i))
    contiguous_hits = sum(
        1 for a, b in zip(matched, matched[1:]) if b == a + 1
    )
    span = matched[-1] - matched[0] + 1
    compactness = qlen / max(1, span)
    prefix_bonus = 0.06 if matched[0] == 0 else 0.0
    boundary_ratio = boundary_hits / qlen
    contig_ratio = contiguous_hits / max(1, qlen - 1) if qlen > 1 else 0.0

    raw = (
        0.15
        + 0.20 * boundary_ratio
        + 0.14 * contig_ratio
        + 0.08 * compactness
        + 0.06 * len_ratio
        + prefix_bonus
    )
    return min(0.65, max(0.05, raw))


def _parse_numeric_query(query: str) -> float | None:
    s = query.strip().lower()
    if s.endswith("m/z"):
        s = s[:-3].strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if val <= 0 or val != val:  # guard <=0 and NaN
        return None
    return val


def mz_match_score(query: str, mz: float) -> float | None:
    """Return a relevance score in ``(0, 1]`` when a numeric query is near ``mz``."""
    q_val = _parse_numeric_query(query)
    if q_val is None:
        return None
    diff = abs(mz - q_val)
    q_str = query.strip().lower().removesuffix("m/z").strip()
    mz_str = f"{mz:.4f}"

    # Very tight match (<= 50 ppm or <= 0.05 Da)
    ppm_tol_da = max(0.05, q_val * 50e-6)
    if diff <= ppm_tol_da:
        return 0.96 - 0.04 * (diff / ppm_tol_da)

    # Prefix match on formatted m/z string (e.g. "743.5" -> "743.5468")
    prefix_floor = 0.0
    if q_str and mz_str.startswith(q_str):
        prefix_floor = 0.88 - min(0.06, diff * 0.05)

    # Close within 1.0 Da
    if diff <= 1.0:
        prox = 0.72 + 0.20 * (1.0 - diff)
        return max(prox, prefix_floor)

    # Moderate window within 5.0 Da
    if diff <= 5.0:
        prox = 0.35 + 0.35 * (1.0 - diff / 5.0)
        return max(prox, prefix_floor)

    if prefix_floor > 0.0:
        return prefix_floor
    return None


def filter_and_rank(query: str, entries: list[Entry], limit: int = 80) -> list[Entry]:
    """Filter and rank palette entries for ``query``.

    Empty query returns a balanced default overview (Views, Analyses, Commands,
    Regions, and top Features capped so the list stays snappy).
    """
    q = query.strip()
    if not q:
        # Balanced overview: lead with a few top hits from each live category (Views,
        # Analyses, Commands, Regions, Features) so the initial 8 rows showcase the full
        # workspace instead of a wall of 9 identical VIEW rows, then append the rest.
        by_cat: dict[str, list[Entry]] = {}
        for e in entries:
            by_cat.setdefault(e.category, []).append(e)
        for cat, lst in by_cat.items():
            if cat == "Feature":
                # Spotlight annotated features first (still ordered by sort_key/m/z within)
                lst.sort(key=lambda e: (1 if e.label.endswith("m/z") else 0, e.sort_key, e.label.lower()))
            elif cat == "Command":
                # Prefer commands with shortcuts first in the empty-query spotlight
                lst.sort(key=lambda e: (0 if e.shortcut else 1, e.label.lower()))
            else:
                lst.sort(key=lambda e: (e.sort_key, e.label.lower()))
        # Spotlight quotas across the 8 visible rows (maintains CATEGORY_ORDER priority)
        quotas = (("View", 2), ("Analysis", 2), ("Command", 2), ("Region", 1), ("Feature", 2))
        out: list[Entry] = []
        used: set[int] = set()
        for cat, cap in quotas:
            for e in by_cat.get(cat, [])[:cap]:
                out.append(e)
                used.add(id(e))
        # Append remaining entries in canonical category order (Features capped at 15)
        for cat in CATEGORY_ORDER:
            rest = [e for e in by_cat.get(cat, []) if id(e) not in used]
            if cat == "Feature":
                rest = rest[:15]
            out.extend(rest)
        return out[:limit]

    q_num = _parse_numeric_query(q)
    scored: list[tuple[float, int, float, str, Entry]] = []

    for entry in entries:
        best: float | None = None

        s_label = fuzzy_score(q, entry.label)
        if s_label is not None:
            best = s_label

        # Also match against detail (e.g., category, menu trail, m/z text) at a slight discount
        if entry.detail:
            s_det = fuzzy_score(q, entry.detail)
            if s_det is not None:
                s_det *= 0.82
                best = s_det if best is None else max(best, s_det)

        # Also match against category name (e.g. typing "region" or "view")
        s_cat = fuzzy_score(q, entry.category)
        if s_cat is not None:
            s_cat *= 0.60
            best = s_cat if best is None else max(best, s_cat)

        # Numeric m/z proximity matching for Features
        if q_num is not None and entry.mz is not None:
            s_mz = mz_match_score(q, entry.mz)
            if s_mz is not None:
                best = s_mz if best is None else max(best, s_mz)

        if best is not None:
            cat_pri = _CATEGORY_PRIORITY.get(entry.category, 99)
            # When query is numeric, let Feature m/z matches rank first naturally by score
            tie_mz = abs(entry.mz - q_num) if (q_num is not None and entry.mz is not None) else entry.sort_key
            # Primary sort: highest score; break near-ties by category priority then sort_key/label
            scored.append((-round(best, 4), cat_pri, tie_mz, entry.label.lower(), entry))

    scored.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    return [row[4] for row in scored[:limit]]


# --------------------------------------------------------------------------- #
# Unified on-open index builder
# --------------------------------------------------------------------------- #

def _view_entries(win) -> list[Entry]:
    entries: list[Entry] = []
    view_loc = getattr(win, "_view_loc", None) or {}
    tabs = getattr(win, "tabs", None)
    seen: set[str] = set()

    for label, loc in view_loc.items():
        if not label or label in seen:
            continue
        outer, inner, inner_idx = loc
        outer_name = ""
        if tabs is not None and isinstance(outer, int) and 0 <= outer < tabs.count():
            outer_name = tabs.tabText(outer)
        # Skip container-slot aliases when inner is a QTabWidget and `label` is
        # just the outer bucket name (not one of the inner tab labels).
        if inner is not None:
            inner_labels = {inner.tabText(i) for i in range(inner.count())}
            if label == outer_name and label not in inner_labels:
                continue
            detail = outer_name if outer_name and outer_name != label else ""
        else:
            detail = {
                "Ion image": "Tissue canvas & spectrum",
                "Segmentation": "Cluster map & dendrogram",
                "Analyze": "Analysis workflows gallery",
                "History": "Saved analysis runs",
                "Report book": "Curated figure export",
            }.get(label, "Workspace")
        seen.add(label)
        entries.append(Entry(
            label=label,
            category="View",
            detail=detail,
            shortcut="",
            action=lambda L=label: win.reveal_view(L),
            icon_name="navigate",
        ))

    # Also include Cohort screens (which live in the on-demand Cohort window)
    cohort_tabs = getattr(win, "_cohort_tabs", None)
    if cohort_tabs is not None:
        for i in range(cohort_tabs.count()):
            label = cohort_tabs.tabText(i)
            if label and label not in seen:
                seen.add(label)
                entries.append(Entry(
                    label=label,
                    category="View",
                    detail="Cohort window",
                    shortcut="",
                    action=lambda L=label: win.reveal_view(L),
                    icon_name="navigate",
                ))
    return entries


def _analysis_entries(win) -> list[Entry]:
    entries: list[Entry] = []
    try:
        from .. import registry
    except Exception:  # noqa: BLE001
        return entries

    gallery_state_fn = getattr(win, "_gallery_state", None)
    if gallery_state_fn is None:
        return entries
    try:
        state = gallery_state_fn()
    except Exception:  # noqa: BLE001
        return entries

    launch_fn = getattr(win, "_launch_card", None)
    for sd in registry.REGISTRY.values():
        try:
            reasons = registry.unmet_needs(state, sd)
        except Exception:  # noqa: BLE001
            continue
        if reasons:
            continue

        def _make_action(step_def):
            def _run():
                if launch_fn is not None:
                    launch_fn(step_def)
                else:
                    from . import gallery, analysisdialog
                    if step_def.id in gallery.CONVERTED and hasattr(win, "open_analysis"):
                        win.open_analysis(analysisdialog.AnalysisDialog(win, step_def))
                    elif hasattr(win, "reveal_view"):
                        win.reveal_view(step_def.view)
            return _run

        entries.append(Entry(
            label=sd.name,
            category="Analysis",
            detail=sd.category or "Analysis",
            shortcut="",
            action=_make_action(sd),
            icon_name="analysis",
        ))
    return entries


def _feature_entries(win) -> list[Entry]:
    entries: list[Entry] = []
    peaks = getattr(win, "peaks", None) or []
    annotate_fn = getattr(win, "annotate", None)
    set_mz_fn = getattr(win, "set_active_mz", None)
    if set_mz_fn is None:
        return entries

    for p in peaks:
        if not isinstance(p, dict) or "mz" not in p:
            continue
        try:
            mz = float(p["mz"])
        except (TypeError, ValueError):
            continue
        ann = (p.get("label_override") or "").strip()
        if not ann and annotate_fn is not None:
            try:
                ann = (annotate_fn(mz) or "").strip()
            except Exception:  # noqa: BLE001
                ann = ""
        label = ann if ann else f"{mz:.4f} m/z"
        bits = [f"{mz:.4f} m/z"]
        snr = p.get("snr")
        if snr is not None:
            try:
                bits.append(f"S/N {float(snr):.0f}")
            except (TypeError, ValueError):
                pass
        detail = " · ".join(bits)
        entries.append(Entry(
            label=label,
            category="Feature",
            detail=detail,
            shortcut="",
            action=lambda m=mz: set_mz_fn(m),
            icon_name="find",
            mz=mz,
            sort_key=mz,
        ))
    return entries


def _region_entries(win) -> list[Entry]:
    entries: list[Entry] = []
    regions = getattr(win, "regions", None) or []
    select_fn = getattr(win, "_select_region_by_name", None)
    if select_fn is None:
        return entries

    for rg in regions:
        if not isinstance(rg, dict):
            continue
        name = (rg.get("name") or "").strip()
        if not name:
            continue
        detail = (rg.get("group") or rg.get("parent") or "Region").strip()
        entries.append(Entry(
            label=name,
            category="Region",
            detail=detail,
            shortcut="",
            action=lambda n=name: select_fn(n),
            icon_name="pick",
        ))
    return entries


def _command_entries(win) -> list[Entry]:
    entries: list[Entry] = []
    menu_bar_fn = getattr(win, "menuBar", None)
    if menu_bar_fn is None:
        return entries
    mbar = menu_bar_fn()
    if mbar is None:
        return entries

    seen_actions: set[int] = set()

    def _walk(menu: QtWidgets.QMenu, trail: str) -> None:
        # Use findChildren(QMenu) rather than QAction.menu() to avoid a PySide6/Shiboken
        # ownership bug where QAction.menu() can destroy the underlying C++ QMenu on GC.
        child_menus = menu.findChildren(
            QtWidgets.QMenu, options=QtCore.Qt.FindDirectChildrenOnly
        )
        submenu_by_action = {id(m.menuAction()): m for m in child_menus}
        for act in menu.actions():
            if act.isSeparator() or isinstance(act, QtWidgets.QWidgetAction):
                continue
            sub = submenu_by_action.get(id(act))
            if sub is not None:
                sub_name = act.text().replace("&", "").strip()
                sub_trail = f"{trail} ▸ {sub_name}" if trail else sub_name
                _walk(sub, sub_trail)
                continue
            if not act.isEnabled():
                continue
            raw_text = act.text().replace("&", "").strip()
            if not raw_text:
                continue
            # Avoid listing the command palette inside itself
            if raw_text.rstrip("….").lower() == "command palette":
                continue
            aid = id(act)
            if aid in seen_actions:
                continue
            seen_actions.add(aid)
            sc_text = act.shortcut().toString(QtGui.QKeySequence.NativeText)
            entries.append(Entry(
                label=raw_text,
                category="Command",
                detail=trail,
                shortcut=sc_text,
                action=act.trigger,
                icon_name="",
                qicon=act.icon() if not act.icon().isNull() else None,
            ))

    top_menus = mbar.findChildren(
        QtWidgets.QMenu, options=QtCore.Qt.FindDirectChildrenOnly
    )
    for sub in top_menus:
        top_name = sub.title().replace("&", "").strip()
        _walk(sub, top_name)
    return entries


def build_index(win) -> list[Entry]:
    """Build a fresh, unified list of palette entries from the live window."""
    entries: list[Entry] = []
    entries.extend(_view_entries(win))
    entries.extend(_analysis_entries(win))
    entries.extend(_command_entries(win))
    entries.extend(_region_entries(win))
    entries.extend(_feature_entries(win))
    return entries


# --------------------------------------------------------------------------- #
# Custom item delegate & CommandPalette dialog
# --------------------------------------------------------------------------- #

_ENTRY_ROLE = QtCore.Qt.UserRole + 101


def _is_dark_palette(pal: QtGui.QPalette | None = None) -> bool:
    if pal is None:
        app = QtWidgets.QApplication.instance()
        pal = app.palette() if app is not None else QtGui.QPalette()
    return pal.color(QtGui.QPalette.Window).lightness() < 128


class _PaletteDelegate(QtWidgets.QStyledItemDelegate):
    """Paints each command-palette row: category pill · bold label · muted detail · shortcut badge."""

    ROW_HEIGHT = 40

    def sizeHint(self, option, index):  # noqa: N802
        sz = super().sizeHint(option, index)
        return QtCore.QSize(sz.width(), self.ROW_HEIGHT)

    def paint(self, painter: QtGui.QPainter, option: QtWidgets.QStyleOptionViewItem, index):  # noqa: N802
        entry = index.data(_ENTRY_ROLE)
        if not isinstance(entry, Entry):
            super().paint(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing, True)

        rect = option.rect.adjusted(6, 2, -6, -2)
        pal = QtWidgets.QApplication.palette()
        dark = _is_dark_palette(pal)
        selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.State_MouseOver)

        # Row background — a calm neutral highlight (Linear-style) with a slim accent
        # marker on the active row, instead of a boxed green fill.
        if selected:
            bg = QtGui.QColor(255, 255, 255, 18) if dark else QtGui.QColor(15, 18, 25, 14)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 7, 7)
            painter.setBrush(QtGui.QColor(common.ACCENT))
            painter.drawRoundedRect(QtCore.QRectF(rect.left() + 1, rect.top() + 9, 3,
                                                  rect.height() - 18), 1.5, 1.5)
        elif hovered:
            bg = QtGui.QColor(255, 255, 255, 10) if dark else QtGui.QColor(15, 18, 25, 8)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 7, 7)

        x = rect.left() + 10
        right_edge = rect.right() - 10
        cy = rect.center().y()

        # 1. Category pill
        pill_colors = _CATEGORY_PILL_COLORS.get(
            entry.category, ("#2f353d", "#c8d1dc", "#eaeef2", "#424a53")
        )
        tok = common.theme_tokens()
        pill_bg = QtGui.QColor(255, 255, 255, 12) if dark else QtGui.QColor(15, 18, 25, 10)
        pill_fg = QtGui.QColor(pill_colors[1] if dark else pill_colors[3])

        pill_font = QtGui.QFont(option.font)
        pill_font.setPointSizeF(max(7.5, pill_font.pointSizeF() - 2.0))
        pill_font.setBold(True)
        pill_fm = QtGui.QFontMetrics(pill_font)
        pill_text = entry.category.upper()
        pill_w = 72                              # uniform chip column → all titles align vertically
        pill_h = 20
        pill_rect = QtCore.QRect(x, cy - pill_h // 2, pill_w, pill_h)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(pill_bg)
        painter.drawRoundedRect(pill_rect, 5, 5)
        painter.setFont(pill_font)
        painter.setPen(pill_fg)
        painter.drawText(pill_rect, QtCore.Qt.AlignCenter, pill_text)
        x = pill_rect.right() + 12

        # 2. Right-aligned shortcut badge (drawn first so we know remaining text width)
        if entry.shortcut:
            sc_font = QtGui.QFont(option.font)
            sc_font.setPointSizeF(max(8.0, sc_font.pointSizeF() - 1.5))
            sc_fm = QtGui.QFontMetrics(sc_font)
            sc_w = sc_fm.horizontalAdvance(entry.shortcut) + 14
            sc_h = 22
            sc_rect = QtCore.QRect(right_edge - sc_w, cy - sc_h // 2, sc_w, sc_h)
            sc_bg = QtGui.QColor(tok["window"])
            sc_bd = QtGui.QColor(tok["hairline_strong"])
            sc_fg = QtGui.QColor(tok["text_muted"])
            painter.setPen(QtGui.QPen(sc_bd, 1.0))
            painter.setBrush(sc_bg)
            painter.drawRoundedRect(sc_rect, 4, 4)
            painter.setFont(sc_font)
            painter.setPen(sc_fg)
            painter.drawText(sc_rect, QtCore.Qt.AlignCenter, entry.shortcut)
            right_edge = sc_rect.left() - 10

        # 3. Bold label + muted detail
        avail_w = max(40, right_edge - x)
        lbl_font = QtGui.QFont(option.font)
        lbl_font.setBold(True)
        lbl_fm = QtGui.QFontMetrics(lbl_font)

        det_font = QtGui.QFont(option.font)
        det_font.setPointSizeF(max(8.0, det_font.pointSizeF() - 1.0))
        det_fm = QtGui.QFontMetrics(det_font)

        text_color = QtGui.QColor(tok["text"])
        muted_color = QtGui.QColor(tok["text_muted"])

        if entry.detail:
            # Show label + muted detail inline if space allows, else elide detail
            lbl_w = lbl_fm.horizontalAdvance(entry.label)
            max_lbl_w = int(avail_w * 0.62)
            if lbl_w <= max_lbl_w:
                elided_lbl = entry.label            # fits — never elide on rounding slop
            else:
                elided_lbl = lbl_fm.elidedText(entry.label, QtCore.Qt.ElideRight, max_lbl_w)
            drawn_lbl_w = lbl_fm.horizontalAdvance(elided_lbl)

            painter.setFont(lbl_font)
            painter.setPen(text_color)
            lbl_rect = QtCore.QRect(x, rect.top(), drawn_lbl_w + 8, rect.height())
            painter.drawText(lbl_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, elided_lbl)

            det_x = x + drawn_lbl_w + 10
            det_w = max(0, right_edge - det_x)
            if det_w > 24:
                elided_det = det_fm.elidedText(entry.detail, QtCore.Qt.ElideRight, det_w)
                painter.setFont(det_font)
                painter.setPen(muted_color)
                det_rect = QtCore.QRect(det_x, rect.top(), det_w, rect.height())
                painter.drawText(det_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, elided_det)
        else:
            elided_lbl = lbl_fm.elidedText(entry.label, QtCore.Qt.ElideRight, avail_w)
            painter.setFont(lbl_font)
            painter.setPen(text_color)
            lbl_rect = QtCore.QRect(x, rect.top(), avail_w, rect.height())
            painter.drawText(lbl_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, elided_lbl)

        painter.restore()


class CommandPalette(QtWidgets.QDialog):
    """Frameless, keyboard-first command palette overlay (560 px wide, top-centered)."""

    WIDTH = 560
    SHADOW_PAD = 18          # transparent margin so the card's soft shadow isn't clipped
    MAX_VISIBLE_ROWS = 8
    LIST_PAD_V = 8           # matches 4px top + 4px bottom padding on #paletteResults
    MAX_LIST_HEIGHT = MAX_VISIBLE_ROWS * _PaletteDelegate.ROW_HEIGHT + LIST_PAD_V

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent, QtCore.Qt.Dialog | QtCore.Qt.FramelessWindowHint)
        self.setObjectName("commandPaletteDialog")
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setModal(False)
        self._scrim_active = False

        self._all_entries: list[Entry] = []
        self._filtered: list[Entry] = []

        self._outer = QtWidgets.QVBoxLayout(self)
        self._outer.setContentsMargins(self.SHADOW_PAD, 6, self.SHADOW_PAD, 2 * self.SHADOW_PAD)
        self._outer.setSpacing(0)

        self._card = QtWidgets.QFrame(self)
        self._card.setObjectName("paletteCard")
        self._card.setFixedWidth(self.WIDTH)
        self._outer.addWidget(self._card, 0, QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop)

        lay = QtWidgets.QVBoxLayout(self._card)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Search bar row
        search_row = QtWidgets.QHBoxLayout()
        search_row.setContentsMargins(14, 10, 12, 10)
        search_row.setSpacing(8)

        self._icon_lbl = QtWidgets.QLabel()
        self._icon_lbl.setFixedSize(18, 18)
        search_row.addWidget(self._icon_lbl)

        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setObjectName("paletteSearch")
        self.search_edit.setPlaceholderText(
            "Jump to view, analysis, ion (m/z or lipid), region, or command…"
        )
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFrame(False)
        self.search_edit.textChanged.connect(self._on_query_changed)
        self.search_edit.installEventFilter(self)
        search_row.addWidget(self.search_edit, 1)

        lay.addLayout(search_row)

        # Divider
        self._divider = QtWidgets.QFrame()
        self._divider.setFrameShape(QtWidgets.QFrame.HLine)
        self._divider.setFixedHeight(1)
        lay.addWidget(self._divider)

        # Results list
        self._model = QtGui.QStandardItemModel(self)
        self.results_list = QtWidgets.QListView()
        self.results_list.setObjectName("paletteResults")
        self.results_list.setModel(self._model)
        self.results_list.setItemDelegate(_PaletteDelegate(self.results_list))
        self.results_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.results_list.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.results_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.results_list.setMouseTracking(True)
        self.results_list.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.results_list.setFocusPolicy(QtCore.Qt.NoFocus)
        self.results_list.clicked.connect(self._on_item_clicked)
        self.results_list.activated.connect(self._on_item_clicked)
        lay.addWidget(self.results_list)

        # Footer divider + hints
        self._footer_div = QtWidgets.QFrame()
        self._footer_div.setFrameShape(QtWidgets.QFrame.HLine)
        self._footer_div.setFixedHeight(1)
        lay.addWidget(self._footer_div)

        footer = QtWidgets.QHBoxLayout()
        footer.setContentsMargins(14, 6, 14, 7)
        self._hint_lbl = QtWidgets.QLabel("↑↓ navigate · ↵ open · Esc close")
        self._count_lbl = QtWidgets.QLabel("")
        footer.addWidget(self._hint_lbl)
        footer.addStretch(1)
        footer.addWidget(self._count_lbl)
        lay.addLayout(footer)

        self._apply_palette_style()

    def _apply_palette_style(self) -> None:
        t = common.theme_tokens()
        bg = t["raised"]
        border = t["hairline_strong"]
        div = t["hairline"]
        text = t["text"]
        muted = t["text_muted"]

        self._card.setStyleSheet(f"""
            QFrame#paletteCard {{
                background: {bg};
                border: 1px solid {border};
                border-radius: 12px;
            }}
            QLineEdit#paletteSearch, QLineEdit#paletteSearch:focus, QLineEdit#paletteSearch:hover {{
                background: transparent;
                color: {text};
                border: none;
                font-size: 14px;
                padding: 2px 0px 2px 4px;
            }}
            QListView#paletteResults {{
                background: transparent;
                outline: none;
                padding: 4px 0px;
            }}
        """)
        self._divider.setStyleSheet(f"background: {div}; border: none;")
        self._footer_div.setStyleSheet(f"background: {div}; border: none;")
        hint_qss = f"color: {muted}; font-size: 11px; background: transparent;"
        spal = self.search_edit.palette()
        spal.setColor(QtGui.QPalette.PlaceholderText, QtGui.QColor(muted))
        self.search_edit.setPalette(spal)
        self._hint_lbl.setStyleSheet(hint_qss)
        self._count_lbl.setStyleSheet(hint_qss)
        pm = common.icon("find", color=muted).pixmap(16, 16)
        self._icon_lbl.setPixmap(pm)
        shadow = self._card.graphicsEffect()
        if not isinstance(shadow, QtWidgets.QGraphicsDropShadowEffect):
            shadow = QtWidgets.QGraphicsDropShadowEffect(self._card)
            shadow.setBlurRadius(38)
            shadow.setOffset(0, 12)
            self._card.setGraphicsEffect(shadow)
        # Always refresh shadow opacity on live Light ↔ Dark toggle
        shadow.setColor(QtGui.QColor(0, 0, 0, 175 if t["mode"] == "dark" else 68))

    def open_with(self, entries: list[Entry]) -> None:
        """Populate with freshly-built entries, position over parent, and focus search."""
        self._apply_palette_style()
        self._all_entries = list(entries)
        self.search_edit.blockSignals(True)
        self.search_edit.clear()
        self.search_edit.blockSignals(False)
        self._on_query_changed("")
        self._position_over_parent()
        self.show()
        self.raise_()
        self.activateWindow()
        self.search_edit.setFocus(QtCore.Qt.PopupFocusReason)

    def _position_over_parent(self) -> None:
        parent = self.parentWidget()
        if parent is not None and parent.isVisible():
            self._scrim_active = True
            top_pad = max(56, int(parent.height() * 0.11))
            self._outer.setContentsMargins(0, top_pad, 0, 0)
            self.setMinimumSize(0, 0)
            self.setMaximumSize(16777215, 16777215)
            top_left = parent.mapToGlobal(QtCore.QPoint(0, 0))
            self.setGeometry(QtCore.QRect(top_left, parent.size()))
        else:
            self._scrim_active = False
            self._outer.setContentsMargins(self.SHADOW_PAD, 6, self.SHADOW_PAD, 2 * self.SHADOW_PAD)
            self.setFixedWidth(self.WIDTH + 2 * self.SHADOW_PAD)
            self.adjustSize()

    def paintEvent(self, ev):  # noqa: N802 (Qt API)
        if self._scrim_active:
            p = QtGui.QPainter(self)
            dark = _is_dark_palette()
            p.fillRect(self.rect(), QtGui.QColor(0, 0, 0, 115) if dark else QtGui.QColor(15, 18, 25, 65))
            p.end()
        super().paintEvent(ev)

    def mousePressEvent(self, ev):  # noqa: N802 (Qt API)
        if self._scrim_active and not self._card.geometry().contains(ev.position().toPoint()):
            self.reject()
            return
        super().mousePressEvent(ev)

    def _on_query_changed(self, text: str) -> None:
        self._filtered = filter_and_rank(text, self._all_entries, limit=80)
        self._model.clear()

        if not self._filtered:
            item = QtGui.QStandardItem("No matching views, analyses, ions, regions, or commands")
            item.setFlags(QtCore.Qt.NoItemFlags)
            item.setForeground(QtGui.QColor(common.theme_tokens()["text_muted"]))
            self._model.appendRow(item)
            self._count_lbl.setText("0 matches")
            self.results_list.setFixedHeight(44)
        else:
            for entry in self._filtered:
                item = QtGui.QStandardItem(entry.label)
                item.setData(entry, _ENTRY_ROLE)
                item.setEditable(False)
                self._model.appendRow(item)
            n = len(self._filtered)
            self._count_lbl.setText(f"{n} match" if n == 1 else f"{n} matches")
            visible_rows = min(self.MAX_VISIBLE_ROWS, n)
            rows_h = visible_rows * _PaletteDelegate.ROW_HEIGHT + self.LIST_PAD_V
            self.results_list.setFixedHeight(max(_PaletteDelegate.ROW_HEIGHT + self.LIST_PAD_V, rows_h))
            self.results_list.setCurrentIndex(self._model.index(0, 0))

        if not self._scrim_active:
            self.adjustSize()

    def _selectable_count(self) -> int:
        return len(self._filtered)

    def _move_selection(self, delta: int) -> None:
        n = self._selectable_count()
        if n == 0:
            return
        cur = self.results_list.currentIndex().row()
        if cur < 0:
            nxt = 0
        else:
            nxt = (cur + delta) % n
        idx = self._model.index(nxt, 0)
        self.results_list.setCurrentIndex(idx)
        self.results_list.scrollTo(idx)

    def _trigger_selected(self) -> None:
        if not self._filtered:
            return
        row = self.results_list.currentIndex().row()
        if row < 0 or row >= len(self._filtered):
            row = 0
        entry = self._filtered[row]
        self.accept()
        QtCore.QTimer.singleShot(0, entry.action)

    def _on_item_clicked(self, index: QtCore.QModelIndex) -> None:
        entry = index.data(_ENTRY_ROLE)
        if isinstance(entry, Entry):
            self.accept()
            QtCore.QTimer.singleShot(0, entry.action)

    def eventFilter(self, obj, event):  # noqa: N802
        if obj is self.search_edit and event.type() == QtCore.QEvent.KeyPress:
            key = event.key()
            if key == QtCore.Qt.Key_Down:
                self._move_selection(1)
                return True
            if key == QtCore.Qt.Key_Up:
                self._move_selection(-1)
                return True
            if key == QtCore.Qt.Key_PageDown:
                self._move_selection(8)
                return True
            if key == QtCore.Qt.Key_PageUp:
                self._move_selection(-8)
                return True
            if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self._trigger_selected()
                return True
            if key == QtCore.Qt.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        if event.key() == QtCore.Qt.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        if event.type() == QtCore.QEvent.WindowDeactivate and self.isVisible():
            self.reject()
        super().changeEvent(event)


class CommandPaletteMixin:
    """Mixin for MainWindow owning the Ctrl+K / ⌘K command palette."""

    def open_command_palette(self) -> CommandPalette:
        """Rebuild the live index and open the command palette overlay."""
        dlg = getattr(self, "_command_palette", None)
        if dlg is None:
            dlg = CommandPalette(self)
            self._command_palette = dlg
        entries = build_index(self)
        dlg.open_with(entries)
        return dlg

    # Alias matching plan-22 naming
    _open_command_palette = open_command_palette
