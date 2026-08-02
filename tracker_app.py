from datetime import date, timedelta

import streamlit as st

from study_tracker import db, logic

st.set_page_config(
    page_title="Study & Habit Tracker",
    page_icon="🗓️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .chip { padding: 0.6rem 1rem; border-radius: 8px; font-weight: 600; text-align: center; }
    .chip-label { font-size: 0.8rem; font-weight: 400; opacity: 0.85; display: block; }
    .chip-ok  { background:#0d3b1e; border-left:4px solid #00cc66; color:#00ff88; }
    .chip-off { background:#3b0d0d; border-left:4px solid #cc0000; color:#ff5555; }
    .chip-na  { background:#2b2b2b; border-left:4px solid #777777; color:#bbbbbb; }
    .focus-box { background:#2b2b00; border-left:4px solid #ccaa00; color:#ffdd44;
                 padding:1rem 1.2rem; border-radius:8px; margin: 0.5rem 0 1rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

db.init_db()


def chip(label, value, off, na=False):
    css = "chip-na" if na else ("chip-off" if off else "chip-ok")
    st.markdown(
        f'<div class="chip {css}"><span class="chip-label">{label}</span>{value}</div>',
        unsafe_allow_html=True,
    )


# ── Sidebar: targets ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🗓️ Study & Habit Tracker")
    st.subheader("🎯 Daily targets")

    settings = db.get_settings()
    with st.form("settings_form"):
        wake_by = st.time_input(
            "Wake-by time", value=logic.parse_time(settings["wake_by"])
        )
        phone_limit = st.number_input(
            "Phone limit (h/day)", value=float(settings["phone_limit_hours"]),
            min_value=0.0, max_value=24.0, step=0.25,
        )
        sleep_goal = st.number_input(
            "Sleep goal (h)", value=float(settings["sleep_goal_hours"]),
            min_value=0.0, max_value=24.0, step=0.25,
        )
        if st.form_submit_button("Save targets"):
            db.save_settings(wake_by.strftime("%H:%M"), phone_limit, sleep_goal)
            st.success("Targets saved.")
            st.rerun()

    settings = db.get_settings()

    st.divider()
    st.subheader("📅 Week")
    picked = st.date_input("Pick any day in the week", value=date.today())
    week_start = logic.week_start(picked)
    week_end = week_start + timedelta(days=6)
    st.caption(f"Showing **{week_start:%b %d}–{week_end:%b %d, %Y}** (Mon–Sun)")


# ── Day cards ─────────────────────────────────────────────────────────────────
def render_tasks(date_str):
    tasks = db.get_tasks(date_str)
    for t in tasks:
        c1, c2, c3, c4 = st.columns([0.09, 0.22, 0.58, 0.11])
        new_done = c1.checkbox("", value=bool(t["done"]), key=f"done_{t['id']}", label_visibility="collapsed")
        if new_done != bool(t["done"]):
            db.set_task_done(t["id"], new_done)
            st.rerun()
        c2.caption(t["block"] or "—")
        c3.markdown(f"~~{t['text']}~~" if t["done"] else t["text"])
        if c4.button("Delete", key=f"del_{t['id']}"):
            db.delete_task(t["id"])
            st.rerun()

    with st.form(key=f"add_{date_str}", clear_on_submit=True, border=False):
        c1, c2, c3 = st.columns([0.25, 0.6, 0.15])
        block = c1.text_input("Block", placeholder="Block (e.g. Test)", label_visibility="collapsed")
        text = c2.text_input("Task", placeholder="Add a study task…", label_visibility="collapsed")
        if c3.form_submit_button("Add") and text.strip():
            db.add_task(date_str, block.strip(), text.strip())
            st.rerun()


def render_daily_log(date_str, settings):
    day = db.get_day(date_str)
    c1, c2, c3, c4 = st.columns(4)

    woke_at = c1.time_input(
        f"Woke (target {settings['wake_by']})",
        value=logic.parse_time(day["woke_at"]),
        key=f"woke_{date_str}",
    )
    bedtime = c2.time_input(
        "Slept at",
        value=logic.parse_time(day["bedtime"]),
        key=f"bed_{date_str}",
    )
    phone_hours = c3.number_input(
        "Phone (h)",
        value=float(day["phone_hours"]) if day["phone_hours"] is not None else 0.0,
        min_value=0.0, max_value=24.0, step=0.25,
        key=f"phone_{date_str}",
    )

    woke_str = woke_at.strftime("%H:%M") if woke_at else None
    bed_str = bedtime.strftime("%H:%M") if bedtime else None
    duration = logic.sleep_hours(bed_str, woke_str)

    with c4:
        st.caption("Sleep duration")
        st.write(f"**{duration} h**" if duration is not None else "—")
        if logic.is_late_wake(woke_str, settings["wake_by"]):
            st.caption("⚠️ woke after target")

    stored = (day["woke_at"], day["bedtime"], day["phone_hours"])
    current = (woke_str, bed_str, phone_hours)
    if current != stored:
        db.upsert_day(date_str, woke_str, bed_str, phone_hours)


st.header(f"Week of {week_start:%B %d} – {week_end:%B %d, %Y}")

for i, d in enumerate(logic.week_dates(week_start)):
    date_str = d.isoformat()
    with st.expander(f"**{logic.WEEKDAY_NAMES[i]}** · {d:%b %d}", expanded=(d == date.today())):
        st.markdown("##### Study tasks")
        render_tasks(date_str)
        st.markdown("##### Daily log")
        render_daily_log(date_str, settings)


# ── Weekly review ─────────────────────────────────────────────────────────────
st.divider()
st.header("📊 Weekly review")

days_by_date = db.get_days_for_range(week_start.isoformat(), week_end.isoformat())
for d in logic.week_dates(week_start):
    days_by_date.setdefault(d.isoformat(), {"woke_at": None, "bedtime": None, "phone_hours": None})
tasks = db.get_tasks_for_range(week_start.isoformat(), week_end.isoformat())

review = logic.compute_week_review(settings, days_by_date, tasks)

c1, c2, c3, c4 = st.columns(4)
with c1:
    chip("Study %", f"{review['study_pct']}%" if review["study_pct"] is not None else "No tasks",
         review["study_off"], na=review["study_pct"] is None)
with c2:
    chip("Avg sleep", f"{review['avg_sleep']} h" if review["avg_sleep"] is not None else "No data",
         review["sleep_off"], na=review["avg_sleep"] is None)
with c3:
    chip("Avg phone", f"{review['avg_phone']} h" if review["avg_phone"] is not None else "No data",
         review["phone_off"], na=review["avg_phone"] is None)
with c4:
    chip("Late wake-ups", f"{review['late_days']} day(s)", review["late_off"])

st.markdown(
    f'<div class="focus-box"><b>Focus for next week:</b> {logic.generate_focus_text(review, settings)}</div>',
    unsafe_allow_html=True,
)

st.markdown("##### Notes")
existing_note = db.get_week_note(week_start.isoformat())
note = st.text_area("Your reflections on this week", value=existing_note, key=f"note_{week_start}",
                     label_visibility="collapsed", height=120)
if note != existing_note:
    db.save_week_note(week_start.isoformat(), note)
