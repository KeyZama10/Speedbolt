"""
utils/ui_components.py — Reusable UI Components & Design System Tokens for AdaptWeld
Provides centralized design tokens and reusable component renderers matching AdaptWeld industrial AI aesthetic.
"""

import textwrap
from typing import List, Dict, Any, Optional

# ==============================================================================
# Centralized Design Tokens (AdaptWeld SOT)
# ==============================================================================
DESIGN_TOKENS = {
    # Color Palette — Backgrounds
    "bg_app": "#050811",
    "bg_surface": "#0b1120",
    "bg_card": "#0f172a",
    "bg_inner": "#070a12",

    # Color Palette — Accents & Borders
    "accent_cyan": "#38bdf8",
    "accent_teal": "#06b6d4",
    "accent_hover": "#0284c7",
    "border_subtle": "#1e293b",
    "border_medium": "#334155",
    "border_cyan": "rgba(56, 189, 248, 0.3)",

    # Color Palette — Status Indicators
    "success_green": "#10b981",
    "success_text": "#34d399",
    "success_bg": "rgba(16, 185, 129, 0.12)",

    "warning_amber": "#f59e0b",
    "warning_text": "#fbbf24",
    "warning_bg": "rgba(245, 158, 11, 0.12)",

    "danger_red": "#ef4444",
    "danger_text": "#f87171",
    "danger_bg": "rgba(239, 68, 68, 0.12)",

    # Color Palette — Typography
    "text_primary": "#f8fafc",
    "text_secondary": "#cbd5e1",
    "text_muted": "#94a3b8",

    # Typography & Spacing
    "font_family": "'Inter', -apple-system, BlinkMacSystemFont, sans-serif",
    "radius_sm": "6px",
    "radius_md": "8px",
    "radius_lg": "12px",
}


# ==============================================================================
# 1. MetricCard
# ==============================================================================
def render_metric_card(
    label: str,
    value: str,
    unit: str = "",
    delta: str = "",
    delta_color: str = "#10b981",
    subtitle: str = "",
    border_color: str = "#1e293b"
) -> str:
    """Renders a glowing industrial metric card."""
    unit_html = f' <span style="font-size:0.9rem; font-weight:400; color:#94a3b8;">{unit}</span>' if unit else ""
    delta_html = f'<p style="margin:4px 0 0 0; font-size:0.75rem; color:{delta_color}; font-weight:600;">{delta}</p>' if delta else ""
    sub_html = f'<p style="margin:2px 0 0 0; font-size:0.72rem; color:#64748b;">{subtitle}</p>' if subtitle else ""

    return textwrap.dedent(f"""\
    <div style="background:#0b1120; border:1px solid {border_color}; border-radius:10px; padding:16px; height:100%;">
        <p style="margin:0 0 4px 0; font-size:0.70rem; font-weight:700; color:#38bdf8; text-transform:uppercase; letter-spacing:0.08em;">
            {label}
        </p>
        <p style="margin:0; font-size:1.8rem; font-weight:900; color:#f8fafc; line-height:1.2;">
            {value}{unit_html}
        </p>
        {delta_html}
        {sub_html}
    </div>
    """)


# ==============================================================================
# 2. StatusBadge
# ==============================================================================
def render_status_badge(text: str, status: str = "success", size: str = "normal") -> str:
    """Renders a status badge pill (success, warning, danger, info)."""
    color_map = {
        "success": ("#10b981", "rgba(16,185,129,0.15)"),
        "warning": ("#f59e0b", "rgba(245,158,11,0.15)"),
        "danger": ("#ef4444", "rgba(239,68,68,0.15)"),
        "fail": ("#ef4444", "rgba(239,68,68,0.15)"),
        "info": ("#38bdf8", "rgba(56,189,248,0.15)"),
    }
    fg, bg = color_map.get(status.lower(), ("#38bdf8", "rgba(56,189,248,0.15)"))
    padding = "2px 8px" if size == "normal" else "4px 12px"
    font_size = "0.72rem" if size == "normal" else "0.85rem"

    return f'<span style="background:{bg}; border:1px solid {fg}; color:{fg}; font-size:{font_size}; font-weight:800; padding:{padding}; border-radius:4px; letter-spacing:0.05em;">{text}</span>'


# ==============================================================================
# 3. SectionHeader
# ==============================================================================
def render_section_header(title: str, subtitle: str = "", icon: str = "⚡") -> str:
    """Renders a section header banner."""
    sub_html = f'<p style="margin:4px 0 0 0; font-size:0.85rem; color:#94a3b8;">{subtitle}</p>' if subtitle else ""
    return textwrap.dedent(f"""\
    <div style="background:rgba(56,189,248,0.05); border-left:4px solid #38bdf8; padding:14px 18px; border-radius:6px; margin-bottom:18px;">
        <h3 style="margin:0; font-size:1.3rem; font-weight:800; color:#f8fafc; display:flex; align-items:center; gap:8px;">
            <span>{icon}</span> {title}
        </h3>
        {sub_html}
    </div>
    """)


# ==============================================================================
# 4. ParameterCard
# ==============================================================================
def render_parameter_card(title: str, parameters: Dict[str, Any], badge_text: str = "", badge_status: str = "info") -> str:
    """Renders a key-value parameter list card."""
    badge_html = render_status_badge(badge_text, status=badge_status) if badge_text else ""
    
    rows_html = ""
    for k, v in parameters.items():
        label = k.replace("_", " ").title()
        rows_html += f"""\
        <tr style="border-bottom:1px solid #1e293b;">
            <td style="padding:6px 0; color:#94a3b8; font-size:0.80rem;">{label}</td>
            <td style="padding:6px 0; color:#f8fafc; font-weight:600; font-size:0.80rem; text-align:right;">{v}</td>
        </tr>
        """

    return textwrap.dedent(f"""\
    <div style="background:#0b1120; border:1px solid #1e293b; border-radius:10px; padding:16px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <span style="font-weight:700; color:#38bdf8; font-size:0.90rem;">{title}</span>
            {badge_html}
        </div>
        <table style="width:100%; border-collapse:collapse;">
            {rows_html}
        </table>
    </div>
    """)


# ==============================================================================
# 5. DecisionCard
# ==============================================================================
def render_decision_card(label: str, sublabel: str = "", status: str = "pass", confidence_level: str = "") -> str:
    """Renders a prominent PASS/FAIL/OUT-OF-DOMAIN decision badge."""
    color_map = {
        "pass": ("#10b981", "rgba(16,185,129,0.12)", "✅"),
        "fail": ("#ef4444", "rgba(239,68,68,0.12)", "❌"),
        "warning": ("#f59e0b", "rgba(245,158,11,0.12)", "⚠️"),
        "out_of_domain": ("#f59e0b", "rgba(245,158,11,0.12)", "⚠️"),
    }
    color, bg, icon = color_map.get(status.lower(), ("#38bdf8", "rgba(56,189,248,0.12)", "ℹ️"))
    conf_html = f'<p style="margin:4px 0 0 0; font-size:0.75rem; color:#94a3b8;">Confidence: <strong style="color:{color};">{confidence_level}</strong></p>' if confidence_level else ""
    sub_html = f'<p style="margin:4px 0 0 0; font-size:0.80rem; color:#94a3b8;">{sublabel}</p>' if sublabel else ""

    return textwrap.dedent(f"""\
    <div style="background:{bg}; border:2px solid {color}; color:{color}; border-radius:10px; padding:18px; text-align:center; margin-bottom:16px;">
        <div style="font-size:1.6rem; font-weight:900;">{icon} {label}</div>
        {sub_html}
        {conf_html}
    </div>
    """)


# ==============================================================================
# 6. SafetyGateCard
# ==============================================================================
def render_safety_gate_card(decision: str, confidence_level: str, reason: str = "", gate_type: str = "Prediction") -> str:
    """Renders a visual Safety Gate decision banner."""
    if "AUTO" in decision.upper():
        label = "AUTO-APPLY"
        color = "#10b981"
        bg = "rgba(16,185,129,0.12)"
        icon = "✅"
        note = "High confidence & qualified range. Adaptation authorized."
    elif "CONFIRM" in decision.upper() or "RECOMMEND" in decision.upper():
        label = "RECOMMEND & CONFIRM"
        color = "#f59e0b"
        bg = "rgba(245,158,11,0.12)"
        icon = "⚠️"
        note = "Medium confidence. Operator confirmation required before applying."
    else:
        label = "HUMAN REVIEW REQUIRED"
        color = "#ef4444"
        bg = "rgba(239,68,68,0.12)"
        icon = "🛑"
        note = "Low confidence or novel input detected. Adaptation BLOCKED."

    reason_html = f'<p style="margin:6px 0 0 0; font-size:0.72rem; color:#64748b;">Rationale: {reason}</p>' if reason else ""

    return textwrap.dedent(f"""\
    <div style="background:{bg}; border:3px solid {color}; border-radius:12px; padding:18px; margin-top:14px;">
        <p style="margin:0 0 4px 0; font-size:0.68rem; font-weight:700; color:{color}; letter-spacing:0.12em; text-transform:uppercase;">
            🛡️ {gate_type.upper()} SAFETY GATE — DECISION SUPPORT ONLY
        </p>
        <p style="margin:0 0 6px 0; font-size:1.4rem; font-weight:900; color:{color};">{icon} {label}</p>
        <p style="margin:0; font-size:0.80rem; color:#94a3b8;">{note}</p>
        <p style="margin:4px 0 0 0; font-size:0.75rem; color:#94a3b8;">Confidence Level: <strong style="color:#f8fafc;">{confidence_level}</strong></p>
        {reason_html}
    </div>
    """)


# ==============================================================================
# 7. ProgressIndicator
# ==============================================================================
def render_progress_indicator(label: str, percentage: float, color: str = "#38bdf8", status_text: str = "") -> str:
    """Renders a horizontal progress bar indicator."""
    pct_clamped = max(0.0, min(100.0, float(percentage)))
    status_html = f'<span style="color:#94a3b8; font-size:0.75rem;">{status_text}</span>' if status_text else f'<span style="color:{color}; font-weight:700; font-size:0.85rem;">{pct_clamped:.1f}%</span>'

    return textwrap.dedent(f"""\
    <div style="margin-bottom:12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
            <span style="font-size:0.80rem; font-weight:600; color:#f8fafc;">{label}</span>
            {status_html}
        </div>
        <div style="background:#1e293b; border-radius:4px; height:8px; width:100%; overflow:hidden;">
            <div style="background:{color}; width:{pct_clamped}%; height:8px; border-radius:4px;"></div>
        </div>
    </div>
    """)


# ==============================================================================
# 8. EmptyState
# ==============================================================================
def render_empty_state(title: str, message: str, icon: str = "📭") -> str:
    """Renders an empty state placeholder card."""
    return textwrap.dedent(f"""\
    <div style="background:#0b1120; border:1px dashed #334155; border-radius:10px; padding:28px; text-align:center; margin:16px 0;">
        <div style="font-size:2.2rem; margin-bottom:8px;">{icon}</div>
        <h4 style="margin:0 0 6px 0; color:#f8fafc; font-size:1.0rem;">{title}</h4>
        <p style="margin:0; font-size:0.80rem; color:#94a3b8;">{message}</p>
    </div>
    """)


# ==============================================================================
# 9. LoadingState
# ==============================================================================
def render_loading_state(message: str = "Processing calculations...", icon: str = "⏳") -> str:
    """Renders a loading placeholder card."""
    return textwrap.dedent(f"""\
    <div style="background:rgba(56,189,248,0.04); border:1px solid #334155; border-radius:8px; padding:16px; text-align:center; margin:12px 0;">
        <span style="font-size:1.2rem; margin-right:8px;">{icon}</span>
        <span style="font-size:0.85rem; color:#38bdf8; font-weight:600;">{message}</span>
    </div>
    """)


# ==============================================================================
# 10. ErrorState
# ==============================================================================
def render_error_state(title: str, error_message: str, suggestion: str = "") -> str:
    """Renders an error message card."""
    sug_html = f'<p style="margin:6px 0 0 0; font-size:0.78rem; color:#f87171;">💡 {suggestion}</p>' if suggestion else ""
    return textwrap.dedent(f"""\
    <div style="background:rgba(239,68,68,0.08); border:1px solid #ef4444; border-radius:8px; padding:16px; margin:12px 0;">
        <strong style="color:#ef4444; font-size:0.90rem;">🚨 {title}</strong>
        <p style="margin:4px 0 0 0; font-size:0.82rem; color:#94a3b8;">{error_message}</p>
        {sug_html}
    </div>
    """)


# ==============================================================================
# 11. DataTable
# ==============================================================================
def render_data_table(headers: List[str], rows: List[List[Any]]) -> str:
    """Renders a clean dark HTML data table."""
    th_html = "".join([f'<th style="padding:8px 10px; text-align:left; color:#38bdf8; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em;">{h}</th>' for h in headers])
    
    tr_html = ""
    for row in rows:
        tds = "".join([f'<td style="padding:8px 10px; color:#f8fafc; font-size:0.82rem;">{str(val)}</td>' for val in row])
        tr_html += f'<tr style="border-bottom:1px solid #1e293b;">{tds}</tr>'

    return textwrap.dedent(f"""\
    <table style="width:100%; border-collapse:collapse; background:#0b1120; border-radius:8px; overflow:hidden;">
        <thead>
            <tr style="border-bottom:2px solid #334155; background:#0f172a;">
                {th_html}
            </tr>
        </thead>
        <tbody>
            {tr_html}
        </tbody>
    </table>
    """)


# ==============================================================================
# 12. ChartContainer
# ==============================================================================
def render_chart_container(title: str, subtitle: str = "") -> str:
    """Returns wrapper header for chart containers."""
    sub_html = f'<p style="margin:2px 0 10px 0; font-size:0.78rem; color:#94a3b8;">{subtitle}</p>' if subtitle else ""
    return textwrap.dedent(f"""\
    <div style="background:#0b1120; border:1px solid #1e293b; border-radius:10px; padding:16px; margin-bottom:16px;">
        <h4 style="margin:0; font-size:0.95rem; font-weight:700; color:#f8fafc;">{title}</h4>
        {sub_html}
    </div>
    """)


# ==============================================================================
# 13. ActionButton
# ==============================================================================
def render_action_button(label: str, icon: str = "⚡", button_type: str = "primary", is_disabled: bool = False) -> str:
    """Renders a styled CTA banner / action button indicator."""
    if button_type == "primary":
        bg = "#38bdf8"
        fg = "#070a12"
        bdr = "#38bdf8"
    else:
        bg = "#1e293b"
        fg = "#f8fafc"
        bdr = "#334155"

    opacity = "0.5" if is_disabled else "1.0"
    cursor = "not-allowed" if is_disabled else "pointer"

    return textwrap.dedent(f"""\
    <div style="background:{bg}; color:{fg}; border:1px solid {bdr}; border-radius:6px; padding:10px 18px; font-weight:700; font-size:0.85rem; display:inline-flex; align-items:center; gap:8px; opacity:{opacity}; cursor:{cursor};">
        <span>{icon}</span> {label}
    </div>
    """)
