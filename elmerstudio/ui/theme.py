"""Engineering-desktop theme with Light and Dark palettes (Fusion based, identical on Windows/macOS/Linux).

Design tokens: colors, text roles and control metrics live here; widgets ask for a role (``pt("caption")``,
``metrics().small_button``) instead of hard-coding sizes, so one base font size (Preferences > Font size) and one
theme mode (Preferences > Interface theme) scale and restyle the whole desktop live without restarting.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QFont, QFontMetrics, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory

# ---------------------------------------------------------------- color palettes
PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "ACCENT": "#2b6cc4",
        "ACCENT_LIGHT": "#d4e6fa",
        "SEL_BORDER": "#7fb3ea",
        "FILE_TAB": "#2559a4",
        "FILE_TAB_HOVER": "#1d4b8d",
        "BORDER": "#c9cdd2",
        "PANEL": "#ffffff",
        "WINDOW": "#eef0f2",
        "TEXT": "#1d1f22",
        "TEXT_STRONG": "#000000",
        "MUTED": "#6b7178",
        "HEADER_BG": "#eceef1",
        "DISABLED_TEXT": "#9aa0a6",
        "ERROR": "#c0392b",
        "ERROR_BG": "#fff1f0",
        "WARNING": "#a05a00",
        "STALE": "#a05a00",
        "OK": "#2e7d32",
        "ALT_BASE": "#f6f8fa",
        "BTN_BASE": "#f2f3f5",
        "TOOLTIP_BG": "#ffffe8",
        "TOOLTIP_TEXT": "#222222",
        "TOOLTIP_BORDER": "#a8a8a8",
        "RIBBON_PANEL": "#fbfbfc",
        "RIBBON_SEP": "#dcdfe3",
        "RIBBON_TAB_TEXT": "#2c2f33",
        "RIBBON_TAB_HOVER": "#e3e8ee",
        "QAT_HOVER": "#dfe7f1",
        "QAT_BORDER": "#b7c9de",
        "RIBBON_BTN_HOVER": "#e2ebf6",
        "RIBBON_BTN_BORDER": "#a9c6e8",
        "RIBBON_BTN_PRESS": "#cfe0f4",
        "RIBBON_BTN_PRESS_BORDER": "#7fa9dc",
        "SEP_HOVER": "#c6d8ee",
        "TAB_BG": "#e4e7eb",
        "TAB_TEXT": "#333333",
        "TAB_HOVER": "#edf1f5",
        "PANE_TITLE": "#222222",
        "TREE_HOVER": "#eef5fd",
        "TREE_HOVER_BORDER": "#e0ecf9",
        "TREE_FOCUS": "#9cc2ee",
        "SETTINGS_TITLE": "#111111",
        "SEC_TOP": "#f6f7f9",
        "SEC_BOT": "#e8eaee",
        "SEC_BORDER": "#d9dce1",
        "SEC_TEXT": "#1f2328",
        "SEC_HOVER": "#e6edf6",
        "UNIT_TEXT": "#444444",
        "SYMBOL_TEXT": "#222222",
        "INPUT_BG": "#ffffff",
        "INPUT_BORDER": "#b9bec5",
        "INPUT_FOCUS": "#3d8ee6",
        "INPUT_RO_BG": "#f3f4f6",
        "INPUT_RO_TEXT": "#555555",
        "COMBO_DROP": "#d0d4d9",
        "BTN_TOP": "#ffffff",
        "BTN_BOT": "#eceef1",
        "BTN_BORDER": "#b4b9c0",
        "BTN_HOVER": "#eef4fb",
        "BTN_PRESS": "#d6e4f4",
        "BTN_DIS_BORDER": "#d0d3d8",
        "HDR_BG": "#eef0f3",
        "HDR_BORDER": "#d5d8dc",
        "GRID": "#e3e5e8",
        "SCROLL_BG": "#f0f1f3",
        "SCROLL_HANDLE": "#c5c9ce",
        "SCROLL_HOVER": "#a9aeb5",
        "MENU_SEP": "#e1e3e6",
        "STATUS_TEXT": "#333333",
        "GRAPHICS_TB": "#f6f7f8",
        "GRAPHICS_INFO": "#555555",
        "CARD_HOVER": "#f3f8fe",
    },
    "dark": {
        "ACCENT": "#4d90e8",
        "ACCENT_LIGHT": "#264266",
        "SEL_BORDER": "#4d90e8",
        "FILE_TAB": "#2b6cc4",
        "FILE_TAB_HOVER": "#397dd6",
        "BORDER": "#3b4048",
        "PANEL": "#23272e",
        "WINDOW": "#1b1e24",
        "TEXT": "#e3e6eb",
        "TEXT_STRONG": "#ffffff",
        "MUTED": "#9aa2ad",
        "HEADER_BG": "#282c34",
        "DISABLED_TEXT": "#6b727d",
        "ERROR": "#ef6b62",
        "ERROR_BG": "#3d2224",
        "WARNING": "#e5a33a",
        "STALE": "#e5a33a",
        "OK": "#5cc971",
        "ALT_BASE": "#282c34",
        "BTN_BASE": "#2c313a",
        "TOOLTIP_BG": "#2c313a",
        "TOOLTIP_TEXT": "#e8ebf0",
        "TOOLTIP_BORDER": "#4b5263",
        "RIBBON_PANEL": "#23272e",
        "RIBBON_SEP": "#383d47",
        "RIBBON_TAB_TEXT": "#c8cdd6",
        "RIBBON_TAB_HOVER": "#2a2f38",
        "QAT_HOVER": "#2c3645",
        "QAT_BORDER": "#425978",
        "RIBBON_BTN_HOVER": "#2c384a",
        "RIBBON_BTN_BORDER": "#446287",
        "RIBBON_BTN_PRESS": "#264266",
        "RIBBON_BTN_PRESS_BORDER": "#4d90e8",
        "SEP_HOVER": "#35537a",
        "TAB_BG": "#1e2228",
        "TAB_TEXT": "#c0c6cf",
        "TAB_HOVER": "#2a2f38",
        "PANE_TITLE": "#e3e6eb",
        "TREE_HOVER": "#2a323e",
        "TREE_HOVER_BORDER": "#344154",
        "TREE_FOCUS": "#4d90e8",
        "SETTINGS_TITLE": "#f0f2f5",
        "SEC_TOP": "#2d323b",
        "SEC_BOT": "#262a32",
        "SEC_BORDER": "#3a3f4a",
        "SEC_TEXT": "#e3e6eb",
        "SEC_HOVER": "#313b4b",
        "UNIT_TEXT": "#b0b7c2",
        "SYMBOL_TEXT": "#d7dce4",
        "INPUT_BG": "#1c2026",
        "INPUT_BORDER": "#444a56",
        "INPUT_FOCUS": "#4d90e8",
        "INPUT_RO_BG": "#262a32",
        "INPUT_RO_TEXT": "#9aa2ad",
        "COMBO_DROP": "#3f4551",
        "BTN_TOP": "#323742",
        "BTN_BOT": "#2a2f38",
        "BTN_BORDER": "#474e5c",
        "BTN_HOVER": "#354154",
        "BTN_PRESS": "#264266",
        "BTN_DIS_BORDER": "#363b45",
        "HDR_BG": "#2a2f38",
        "HDR_BORDER": "#3b4048",
        "GRID": "#343942",
        "SCROLL_BG": "#1e2228",
        "SCROLL_HANDLE": "#424854",
        "SCROLL_HOVER": "#555d6d",
        "MENU_SEP": "#383d47",
        "STATUS_TEXT": "#c8cdd6",
        "GRAPHICS_TB": "#252930",
        "GRAPHICS_INFO": "#b0b7c2",
        "CARD_HOVER": "#2a3545",
    },
}

THEMES = ("light", "dark")

# ---------------------------------------------------------------- active color tokens (updated by apply())
ACCENT = PALETTES["light"]["ACCENT"]
ACCENT_LIGHT = PALETTES["light"]["ACCENT_LIGHT"]
SEL_BORDER = PALETTES["light"]["SEL_BORDER"]
FILE_TAB = PALETTES["light"]["FILE_TAB"]
BORDER = PALETTES["light"]["BORDER"]
PANEL = PALETTES["light"]["PANEL"]
WINDOW = PALETTES["light"]["WINDOW"]
TEXT = PALETTES["light"]["TEXT"]
MUTED = PALETTES["light"]["MUTED"]
HEADER_BG = PALETTES["light"]["HEADER_BG"]
DISABLED_TEXT = PALETTES["light"]["DISABLED_TEXT"]
ERROR = PALETTES["light"]["ERROR"]
ERROR_BG = PALETTES["light"]["ERROR_BG"]
WARNING = PALETTES["light"]["WARNING"]
STALE = PALETTES["light"]["STALE"]
OK = PALETTES["light"]["OK"]

# ---------------------------------------------------------------- text roles (points relative to the base font)
BASE_PT = 9.0
ROLES = {
    "ui": 0.0,              # labels, tree, fields, menus
    "caption": -1.0,        # ribbon group titles, status hints
    "mono": -1.0,           # log, Elmer input file
    "heading": 2.0,         # Settings window title
    "tile": 2.0,            # New window tiles
    "display": 5.0,         # wizard titles
    # plots (VTK and matplotlib): the same scale, so a larger desktop font gives larger legends too
    "plot_axis": 0.0,
    "plot_legend": 1.0,
    "plot_small": -1.0,
    "plot_annotation": 2.0,
    "plot_title": 3.0,
}
MIN_PT = 6.0
_base = BASE_PT
_mode = "light"


def current_mode() -> str:
    return _mode


def current_pt() -> float:
    return _base


def _sync_tokens(mode: str):
    p = PALETTES[mode]
    g = globals()
    for key in ("ACCENT", "ACCENT_LIGHT", "SEL_BORDER", "FILE_TAB", "BORDER", "PANEL", "WINDOW", "TEXT",
                "MUTED", "HEADER_BG", "DISABLED_TEXT", "ERROR", "ERROR_BG", "WARNING", "STALE", "OK"):
        g[key] = p[key]


def pt(role: str = "ui") -> float:
    """Point size of a text role at the current base font size."""
    return max(MIN_PT, _base + ROLES.get(role, 0.0) * _base / BASE_PT)


def plot_pt(role: str) -> int:
    return int(round(pt(role)))


@dataclass
class Metrics:
    """Control sizes derived from the font (logical pixels), so text never clips at larger fonts."""
    line: int               # one line of ui text
    small_icon: int
    large_icon: int
    small_button: int       # height of a small ribbon button (icon or one text line)
    large_button_w: int     # minimum width of a large ribbon button
    ribbon_panel: int       # height of the ribbon's command panel (three small rows + the group title)


def metrics() -> Metrics:
    f = QFont(QApplication.font()) if QApplication.instance() else QFont()
    f.setPointSizeF(pt("ui"))
    line = QFontMetrics(f).height()
    cf = QFont(f)
    cf.setPointSizeF(pt("caption"))
    cap = QFontMetrics(cf).height()
    small_icon = 16 if line <= 20 else 20
    large_icon = 32 if line <= 20 else 40
    small = max(small_icon, line) + 6
    # three small rows or a large icon over two text lines (plus the button's frame and padding, 12 px measured
    # with the Fusion style and this style sheet), the group title and the margins
    large = large_icon + 2 * line + 12
    panel = max(3 * small, large) + cap + 8
    return Metrics(line, small_icon, large_icon, small, max(46, 4 * line), panel)


def qss(mode: str | None = None) -> str:
    p = PALETTES[mode if mode in PALETTES else _mode]
    return f"""
QMainWindow, QDialog {{ background: {p['WINDOW']}; }}
QWidget {{ color: {p['TEXT']}; }}
QToolTip {{ background: {p['TOOLTIP_BG']}; color: {p['TOOLTIP_TEXT']}; border: 1px solid {p['TOOLTIP_BORDER']}; padding: 3px; }}

/* ---------- ribbon ---------- */
#RibbonBar {{ background: {p['WINDOW']}; border-bottom: 1px solid {p['BORDER']}; }}
#QuickAccess {{ background: {p['WINDOW']}; }}
#QuickAccess QToolButton {{ border: 1px solid transparent; border-radius: 2px; padding: 1px; }}
#QuickAccess QToolButton:hover {{ background: {p['QAT_HOVER']}; border-color: {p['QAT_BORDER']}; }}
#RibbonTabs QTabBar::tab {{ background: transparent; border: 1px solid transparent; border-bottom: none;
    padding: 4px 13px 5px 13px; margin-right: 1px; color: {p['RIBBON_TAB_TEXT']}; }}
#RibbonTabs QTabBar::tab:hover {{ background: {p['RIBBON_TAB_HOVER']}; }}
#RibbonTabs QTabBar::tab:selected {{ background: {p['RIBBON_PANEL']}; border-color: {p['BORDER']}; color: {p['TEXT_STRONG']}; }}
#FileButton {{ background: {p['FILE_TAB']}; color: white; border: none; padding: 4px 16px 5px 16px; font-weight: 600; }}
#FileButton:hover {{ background: {p['FILE_TAB_HOVER']}; }}
#FileButton::menu-indicator {{ image: none; width: 0; }}
#RibbonPanel {{ background: {p['RIBBON_PANEL']}; border-top: 1px solid {p['BORDER']}; }}
#RibbonGroup {{ background: transparent; }}
#RibbonGroupTitle {{ color: {p['MUTED']}; font-size: {pt("caption"):.1f}pt; }}
#RibbonSep {{ background: {p['RIBBON_SEP']}; }}
#RibbonPanel QToolButton {{ border: 1px solid transparent; border-radius: 2px; padding: 1px 3px; background: transparent; }}
#RibbonPanel QToolButton:hover {{ background: {p['RIBBON_BTN_HOVER']}; border-color: {p['RIBBON_BTN_BORDER']}; }}
#RibbonPanel QToolButton:pressed, #RibbonPanel QToolButton:checked {{ background: {p['RIBBON_BTN_PRESS']}; border-color: {p['RIBBON_BTN_PRESS_BORDER']}; }}
#RibbonPanel QToolButton:disabled {{ color: {p['DISABLED_TEXT']}; }}
#RibbonPanel QToolButton::menu-indicator {{ subcontrol-position: bottom center; subcontrol-origin: padding; bottom: -1px; }}

/* ---------- docks / pane headers ---------- */
QDockWidget {{ titlebar-close-icon: none; font-weight: 600; }}
QDockWidget::title {{ background: {p['HEADER_BG']}; padding: 4px 6px; border-bottom: 1px solid {p['BORDER']}; text-align: left; }}
QMainWindow::separator {{ background: {p['WINDOW']}; width: 5px; height: 5px; }}
QMainWindow::separator:hover {{ background: {p['SEP_HOVER']}; }}
QTabBar::tab {{ background: {p['TAB_BG']}; border: 1px solid {p['BORDER']}; padding: 4px 12px; margin-right: -1px; color: {p['TAB_TEXT']}; }}
QTabBar::tab:selected {{ background: {p['PANEL']}; border-bottom-color: {p['PANEL']}; color: {p['TEXT_STRONG']}; border-top: 2px solid {p['ACCENT']}; }}
QTabBar::tab:hover:!selected {{ background: {p['TAB_HOVER']}; }}
QTabWidget::pane {{ border: 1px solid {p['BORDER']}; background: {p['PANEL']}; top: -1px; }}
#PaneHeader {{ background: {p['HEADER_BG']}; border-bottom: 1px solid {p['BORDER']}; }}
#PaneTitle {{ font-weight: 600; color: {p['PANE_TITLE']}; }}
#PaneToolbar QToolButton {{ border: 1px solid transparent; border-radius: 2px; padding: 1px; }}
#PaneToolbar QToolButton:hover {{ background: {p['QAT_HOVER']}; border-color: {p['QAT_BORDER']}; }}
#PaneToolbar QToolButton:checked {{ background: {p['RIBBON_BTN_PRESS']}; border-color: {p['RIBBON_BTN_PRESS_BORDER']}; }}
#TreeFilter {{ border: 1px solid {p['BORDER']}; padding: 1px 4px; }}

/* ---------- tree ---------- */
QTreeView {{ background: {p['PANEL']}; border: none; show-decoration-selected: 1; outline: 0; }}
QTreeView::item {{ padding: 2px 2px; border: 1px solid transparent; }}
QTreeView::item:hover {{ background: {p['TREE_HOVER']}; border-color: {p['TREE_HOVER_BORDER']}; }}
QTreeView::item:selected {{ background: {p['ACCENT_LIGHT']}; border: 1px solid {p['SEL_BORDER']}; color: {p['TEXT_STRONG']}; }}
QTreeView:focus {{ border: 1px solid {p['TREE_FOCUS']}; }}

/* ---------- settings forms ---------- */
#SettingsArea, #SettingsBody {{ background: {p['PANEL']}; }}
#SettingsTitle {{ font-size: {pt("heading"):.1f}pt; font-weight: 600; color: {p['SETTINGS_TITLE']}; }}
#SettingsSubtitle {{ color: {p['MUTED']}; }}
#SectionHeader {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {p['SEC_TOP']}, stop:1 {p['SEC_BOT']});
    border-top: 1px solid {p['SEC_BORDER']}; border-bottom: 1px solid {p['SEC_BORDER']}; text-align: left; padding: 3px 4px;
    font-weight: 600; color: {p['SEC_TEXT']}; }}
#SectionHeader:hover {{ background: {p['SEC_HOVER']}; }}
#UnitLabel {{ color: {p['UNIT_TEXT']}; }}
#SymbolLabel {{ color: {p['SYMBOL_TEXT']}; font-style: italic; }}
#FieldError {{ color: {p['ERROR']}; font-size: {pt("caption"):.1f}pt; }}
#FieldNote {{ color: {p['WARNING']}; font-size: {pt("caption"):.1f}pt; }}
#SelectionCount {{ color: {p['MUTED']}; }}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {p['INPUT_BG']}; color: {p['TEXT']}; border: 1px solid {p['INPUT_BORDER']}; border-radius: 1px; padding: 2px 4px;
    selection-background-color: {p['ACCENT']}; selection-color: #ffffff; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {p['INPUT_FOCUS']}; }}
QLineEdit[error="true"] {{ background: {p['ERROR_BG']}; border-color: {p['ERROR']}; }}
QLineEdit[draft="true"] {{ border-style: dashed; border-color: {p['INPUT_FOCUS']}; }}
QLineEdit[warn="true"] {{ border-color: {p['WARNING']}; }}
QLineEdit:read-only {{ background: {p['INPUT_RO_BG']}; color: {p['INPUT_RO_TEXT']}; }}
QComboBox::drop-down {{ border-left: 1px solid {p['COMBO_DROP']}; width: 16px; }}
QComboBox QAbstractItemView {{ background: {p['PANEL']}; color: {p['TEXT']}; selection-background-color: {p['ACCENT_LIGHT']}; selection-color: {p['TEXT_STRONG']}; }}
QPushButton {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {p['BTN_TOP']}, stop:1 {p['BTN_BOT']}); border: 1px solid {p['BTN_BORDER']};
    border-radius: 2px; padding: 3px 10px; color: {p['TEXT']}; }}
QPushButton:hover {{ border-color: {p['RIBBON_BTN_PRESS_BORDER']}; background: {p['BTN_HOVER']}; }}
QPushButton:pressed {{ background: {p['BTN_PRESS']}; }}
QPushButton:default {{ border-color: {p['ACCENT']}; }}
QPushButton:disabled {{ color: {p['DISABLED_TEXT']}; border-color: {p['BTN_DIS_BORDER']}; }}
QHeaderView::section {{ background: {p['HDR_BG']}; color: {p['TEXT']}; border: none; border-right: 1px solid {p['HDR_BORDER']};
    border-bottom: 1px solid {p['HDR_BORDER']}; padding: 3px 5px; font-weight: 600; }}
QTableView, QTableWidget, QListWidget {{ background: {p['PANEL']}; color: {p['TEXT']}; border: 1px solid {p['BORDER']}; gridline-color: {p['GRID']};
    selection-background-color: {p['ACCENT_LIGHT']}; selection-color: {p['TEXT_STRONG']}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 13px; height: 13px; }}
QScrollArea {{ border: none; background: {p['PANEL']}; }}
QScrollBar:vertical {{ background: {p['SCROLL_BG']}; width: 12px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {p['SCROLL_HANDLE']}; min-height: 24px; border-radius: 5px; margin: 2px; }}
QScrollBar::handle:vertical:hover {{ background: {p['SCROLL_HOVER']}; }}
QScrollBar:horizontal {{ background: {p['SCROLL_BG']}; height: 12px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {p['SCROLL_HANDLE']}; min-width: 24px; border-radius: 5px; margin: 2px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QMenu {{ background: {p['PANEL']}; color: {p['TEXT']}; border: 1px solid {p['INPUT_BORDER']}; padding: 3px 0; }}
QMenu::item {{ padding: 4px 26px 4px 26px; }}
QMenu::item:selected {{ background: {p['ACCENT_LIGHT']}; color: {p['TEXT_STRONG']}; }}
QMenu::item:disabled {{ color: {p['DISABLED_TEXT']}; }}
QMenu::separator {{ height: 1px; background: {p['MENU_SEP']}; margin: 3px 6px; }}
QMenu::icon {{ padding-left: 6px; }}
QStatusBar {{ background: {p['WINDOW']}; border-top: 1px solid {p['BORDER']}; color: {p['STATUS_TEXT']}; }}
QStatusBar QLabel {{ padding: 0 6px; }}
#StatusState {{ color: {p['MUTED']}; }}
#StatusState[state="stale"] {{ color: {p['STALE']}; }}
#StatusState[state="error"] {{ color: {p['ERROR']}; font-weight: 600; }}
#StatusState[state="ok"] {{ color: {p['OK']}; }}
QProgressBar {{ border: 1px solid {p['INPUT_BORDER']}; border-radius: 1px; background: {p['PANEL']}; color: {p['TEXT']}; text-align: center; height: 14px; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #5aa65a, stop:1 #3e8a3e); }}
#GraphicsToolbar {{ background: {p['GRAPHICS_TB']}; border-bottom: 1px solid {p['BORDER']}; }}
#GraphicsToolbar QToolButton {{ border: 1px solid transparent; border-radius: 2px; padding: 1px; }}
#GraphicsToolbar QToolButton:hover {{ background: {p['QAT_HOVER']}; border-color: {p['QAT_BORDER']}; }}
#GraphicsToolbar QToolButton:checked {{ background: {p['RIBBON_BTN_PRESS']}; border-color: {p['RIBBON_BTN_PRESS_BORDER']}; }}
#GraphicsSep {{ color: {p['BORDER']}; padding: 0 3px; }}
#GraphicsInfo, #TableTitle {{ color: {p['GRAPHICS_INFO']}; padding: 0 6px; }}
#MessagesView {{ background: {p['PANEL']}; color: {p['TEXT']}; border: none; font-family: "Consolas", "Menlo", "DejaVu Sans Mono", monospace;
    font-size: {pt("mono"):.1f}pt; }}
#MessagesPlain {{ background: {p['PANEL']}; color: {p['TEXT']}; border: none; }}
#WizardTitle {{ font-size: {pt("display"):.1f}pt; font-weight: 600; color: {p['TEXT']}; }}
#WizardCard {{ background: {p['PANEL']}; border: 1px solid {p['BORDER']}; border-radius: 3px; }}
#WizardCard:hover {{ border-color: {p['ACCENT']}; background: {p['CARD_HOVER']}; }}
#NewTile {{ background: {p['PANEL']}; border: 1px solid {p['BORDER']}; border-radius: 4px; padding: 12px; font-size: {pt("tile"):.1f}pt; }}
#NewTile:hover {{ border: 2px solid {p['ACCENT']}; background: {p['CARD_HOVER']}; }}
"""


QSS = None       # kept for scripts that imported the old constant; apply() fills it


def apply(app: QApplication, font_pt: float | None = None, mode: str | None = None):
    """Apply the theme live. *font_pt*: base font size in points; *mode*: 'light' or 'dark'."""
    global _base, _mode, QSS
    import os
    if font_pt is None and os.environ.get("ELMERSTUDIO_FONT_PT"):
        font_pt = float(os.environ["ELMERSTUDIO_FONT_PT"])          # tests and screenshots at other sizes
    if font_pt is None:
        try:
            from PySide6.QtCore import QSettings
            font_pt = float(QSettings("ElmerStudio", "ElmerStudio").value("font_pt", BASE_PT))
        except (TypeError, ValueError):
            font_pt = BASE_PT
    if mode is None and os.environ.get("ELMERSTUDIO_THEME"):
        mode = os.environ["ELMERSTUDIO_THEME"].strip().lower()
    if mode is None:
        try:
            from PySide6.QtCore import QSettings
            mode = str(QSettings("ElmerStudio", "ElmerStudio").value("ui_theme", "light") or "light").strip().lower()
        except (TypeError, ValueError):
            mode = "light"
    if mode not in PALETTES:
        mode = "light"
    _mode = mode
    _sync_tokens(mode)
    _base = min(16.0, max(7.0, float(font_pt)))
    p = PALETTES[mode]
    app.setStyle(QStyleFactory.create("Fusion"))
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(p["WINDOW"]))
    pal.setColor(QPalette.WindowText, QColor(p["TEXT"]))
    pal.setColor(QPalette.Base, QColor(p["PANEL"]))
    pal.setColor(QPalette.AlternateBase, QColor(p["ALT_BASE"]))
    pal.setColor(QPalette.Text, QColor(p["TEXT"]))
    pal.setColor(QPalette.Button, QColor(p["BTN_BASE"]))
    pal.setColor(QPalette.ButtonText, QColor(p["TEXT"]))
    pal.setColor(QPalette.Highlight, QColor(p["ACCENT"]))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ToolTipBase, QColor(p["TOOLTIP_BG"]))
    pal.setColor(QPalette.ToolTipText, QColor(p["TOOLTIP_TEXT"]))
    pal.setColor(QPalette.Link, QColor(p["ACCENT"]))
    pal.setColor(QPalette.PlaceholderText, QColor(p["DISABLED_TEXT"]))
    for group in (QPalette.Disabled,):
        pal.setColor(group, QPalette.WindowText, QColor(p["DISABLED_TEXT"]))
        pal.setColor(group, QPalette.Text, QColor(p["DISABLED_TEXT"]))
        pal.setColor(group, QPalette.ButtonText, QColor(p["DISABLED_TEXT"]))
    app.setPalette(pal)
    f = QFont()
    for fam in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Ubuntu", "Noto Sans", "DejaVu Sans", "Arial"):
        f.setFamily(fam)
        if QFont(fam).exactMatch() or fam == "Arial":
            break
    f.setPointSizeF(pt("ui"))
    app.setFont(f)
    QSS = qss(mode)
    app.setStyleSheet(QSS)


def set_base_pt(value: float):
    """For tests and the Preferences dialog: change the base size without re-styling (apply() re-styles)."""
    global _base
    _base = float(value)


def set_mode(mode: str):
    """For tests and the Preferences dialog: change the active palette without re-styling (apply() re-styles)."""
    global _mode
    if mode in PALETTES:
        _mode = mode
        _sync_tokens(mode)
