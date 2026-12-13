"""Coaching feedback: turns what the models found into what to do about it."""

import numpy as np
import pandas as pd

# ---- What to say for each issue ----

COACHING = {
    "curl": {
        "fast_lowering": {
            "name": "lowering too fast",
            "seen": "the weight dropped on the way down instead of being lowered",
            "why": "the lowering half is where the muscle does controlled work; "
                   "dropping it skips that work and jars the elbow",
            "fix": ["Lower the weight so you can control the way down",
                    "Count 3 seconds on the way down, 2 on the way up",
                    "Keep tension at the bottom: stop just before the arm locks straight"],
            "cues": ["Control the way down: 3 s", "Lower like it's heavy glass",
                     "Fight the weight on the way down"],
            "drill": ["Slow negatives: 5 reps taking 5 seconds to lower, rest, repeat",
                      "Pause reps: stop for 1 second halfway down on every rep"],
            "setup": ["Count out loud or use a metronome app at 60 beats per minute",
                      "Watch your forearm in a mirror: it should move at an even speed"],
            "easier": ["Use a dumbbell one or two steps lighter",
                       "Do the lowering only: help the weight up with the other hand, "
                       "lower with one"],
            "load": True},
        "swing": {
            "name": "swinging the weight",
            "seen": "the body or shoulder moved to get the weight up (momentum)",
            "why": "momentum takes the work away from the biceps and strains the lower back",
            "fix": ["Lower the weight until you can lift it with the arm alone",
                    "Stand tall, brace your stomach, knees soft",
                    "Start each rep from a dead stop at the bottom"],
            "cues": ["Body still, lift with the arm", "Ribs down, stomach tight",
                     "Statue body, moving forearm"],
            "drill": ["Wall curls: back, head and elbows against a wall so the body cannot swing",
                      "Dead-stop curls: pause 1 second at the bottom of every rep"],
            "setup": ["Feet hip-width apart, one foot slightly forward for balance",
                      "Squeeze your glutes during the set to lock the hips"],
            "easier": ["Seated curls on a bench with back support",
                       "Use a lighter dumbbell, or curl one arm at a time"],
            "load": True},
        "elbow_drift": {
            "name": "elbow drifting forward",
            "seen": "the elbow moved forward and up as the weight rose",
            "why": "the shoulder takes over and the biceps does less",
            "fix": ["Pin the elbow to your side, as if holding a towel under the arm",
                    "Only the forearm moves; the upper arm stays vertical",
                    "Stop the curl when the forearm is vertical, not at the shoulder"],
            "cues": ["Elbow pinned to your side", "Elbows glued to your ribs",
                     "Only the forearm moves"],
            "drill": ["Towel curls: hold a rolled towel between elbow and ribs; "
                      "don't let it drop",
                      "Wall curls: elbows touching the wall behind you the whole set"],
            "setup": ["Film yourself from the side (as for recording): the upper arm "
                      "should stay vertical",
                      "Use a slightly lighter weight so the shoulder does not need to help"],
            "easier": ["Preacher-style curl with the upper arm resting on a bench back "
                       "or your thigh (concentration curl)"],
            "load": False},
        "partial_range": {
            "name": "partial range of motion",
            "seen": "the reps did not go through the full bend and straighten",
            "why": "the muscle only gets stronger in the range you train",
            "fix": ["Straighten the arm fully at the bottom (without locking hard)",
                    "Curl until the forearm is about vertical",
                    "If the full range is too hard, use a lighter weight"],
            "cues": ["Full range: straighten, then curl high", "All the way down, all the way up",
                     "Touch the bottom, squeeze the top"],
            "drill": ["Top squeeze: hold 1 second at the top of each rep",
                      "Bottom pause: straighten fully and pause 1 second before each curl"],
            "setup": ["Use a mirror side-on to check the arm straightens at the bottom",
                      "Choose a weight you can move through the full range for all reps"],
            "easier": ["Lighter dumbbell, or a resistance band for full-range practice"],
            "load": True},
        "partial_lowering": {
            "name": "not lowering all the way",
            "seen": "the arm did not straighten at the bottom between reps",
            "why": "the stretched part of the movement is skipped",
            "fix": ["Let the arm straighten at the bottom of every rep",
                    "Pause for a moment at the bottom before the next curl"],
            "cues": ["Straighten fully at the bottom", "Reset at the bottom"],
            "drill": ["Bottom pause: 1 second with a straight arm before every rep"],
            "setup": ["Check the bottom position in a mirror"],
            "easier": ["A lighter weight that you can control down to a straight arm"],
            "load": False},
        "fast_lifting": {
            "name": "jerking the weight up",
            "seen": "the lift was much faster than the lowering",
            "why": "a jerky start usually means momentum, not muscle",
            "fix": ["Start the lift smoothly from a still arm",
                    "Aim for about 2 seconds up"],
            "cues": ["Smooth start, 2 s up", "Squeeze it up, don't throw it"],
            "drill": ["Dead-stop curls: pause at the bottom, then lift slowly"],
            "setup": ["Count '1, 2' on the way up"],
            "easier": ["Lighter dumbbell until the start of the lift is smooth"],
            "load": True},
    },
    "arm_abduction": {
        "shrug": {
            "name": "shrugging the shoulder",
            "seen": "the shoulder rose toward the ear as the arm went up",
            "why": "the neck muscles (upper trapezius) take over from the shoulder "
                   "muscles you are training",
            "fix": ["Set the shoulder down and back before each rep",
                    "Keep a long neck as the arm rises",
                    "Stop at shoulder height; use less weight if the shrug continues"],
            "cues": ["Shoulder down, long neck", "Shoulders away from your ears",
                     "Reach out to the side, not up"],
            "drill": ["Shoulder set: before each rep, shrug up, then draw the shoulder "
                      "down and back and hold it there",
                      "Wall slides out to the side with the shoulder kept down"],
            "setup": ["Face a mirror and watch the gap between shoulder and ear",
                      "Hold the weight with the thumb slightly up (thumbs-up grip)"],
            "easier": ["No weight, or a light resistance band",
                       "Raise only to about 60-70 degrees until there is no shrug"],
            "load": True},
        "lean": {
            "name": "leaning to the side",
            "seen": "the body tilted away to help lift the arm",
            "why": "leaning means the shoulder is not doing the work, and it loads the spine",
            "fix": ["Stand tall with feet hip-width apart and brace your stomach",
                    "Lift only as high as you can without tilting",
                    "Use a lighter weight or none until the body stays still"],
            "cues": ["Body upright, no tilting", "Head stays over your hips",
                     "Tall spine, still trunk"],
            "drill": ["Wall-back raises: stand with back and head against a wall",
                      "Single-arm raises holding a sturdy support with the other hand"],
            "setup": ["Feet hip-width, knees soft, stomach braced",
                      "Use a mirror: shoulders should stay level as the arm rises"],
            "easier": ["Seated raises on a chair, back upright",
                       "Lighter weight, or no weight"],
            "load": True},
        "bent_elbow": {
            "name": "bending the elbow",
            "seen": "the elbow bent during the raise",
            "why": "a bent arm shortens the lever and makes the exercise easier than intended",
            "fix": ["Keep the arm long with a soft, fixed elbow",
                    "Lead with the back of the hand, thumb slightly forward"],
            "cues": ["Arm long, elbow fixed", "Reach for the wall beside you",
                     "Long arm, soft elbow"],
            "drill": ["Slow raises with a very light weight, keeping the same elbow angle "
                      "all the way"],
            "setup": ["Lock in a slight bend at the start and keep exactly that bend"],
            "easier": ["Lighter weight, or a resistance band anchored under the foot"],
            "load": False},
        "partial_range": {
            "name": "not reaching shoulder height",
            "seen": "the arm stopped below shoulder height",
            "why": "the top of the movement is where the shoulder works hardest",
            "fix": ["Raise until the arm is level with the shoulder",
                    "If you cannot get there, lower the weight",
                    "Pause for a second at the top"],
            "cues": ["Up to shoulder height", "Hand level with your shoulder",
                     "Make a T at the top"],
            "drill": ["Top holds: hold the arm at shoulder height for 2 seconds each rep"],
            "setup": ["Put a marker (tape on a door frame or mirror) at shoulder height "
                      "and lift to it"],
            "easier": ["Lighter weight or none until you reach shoulder height pain-free"],
            "load": True},
    },
    "arm_vw": {
        "lean": {
            "name": "leaning or arching",
            "seen": "the trunk moved to help the arms move",
            "why": "the upper-back muscles you are training do less work",
            "fix": ["Brace your stomach and keep the ribs down",
                    "Move only the arms; the trunk stays still"],
            "cues": ["Trunk still, ribs down", "Don't arch your back",
                     "Stomach tight, arms move"],
            "drill": ["Wall V-to-W: back, head and arms against a wall",
                      "Lying V-to-W: face down on the floor, lift and move the arms"],
            "setup": ["Stand with a slight bend in the knees and stomach braced",
                      "Use a mirror side-on to check the lower back stays flat"],
            "easier": ["Do it seated with back support",
                       "Smaller range until the trunk stays still"],
            "load": False},
        "partial_range": {
            "name": "small range of motion",
            "seen": "the arms did not reach the full V or the full W",
            "why": "the shoulder blades only get trained through the range you use",
            "fix": ["Reach fully overhead into the V",
                    "Pull the elbows down and back into the W, squeezing the shoulder blades"],
            "cues": ["Full V up, full W down", "Reach long, then squeeze back",
                     "Elbows to back pockets"],
            "drill": ["Pause at both ends: 2 seconds in the V and 2 seconds in the W",
                      "Shoulder-blade squeezes: pinch the blades together for 5 seconds"],
            "setup": ["Face a mirror and check both ends of the movement"],
            "easier": ["Do one arm at a time to focus on range"],
            "load": False},
        "uneven_arms": {
            "name": "uneven arms",
            "seen": "one arm moved higher or earlier than the other",
            "why": "the weaker side lets the stronger side do the work",
            "fix": ["Move both arms at the same speed",
                    "Check in a mirror that both hands are level",
                    "Slow down so the weaker arm can keep up"],
            "cues": ["Both arms together", "Mirror the sides",
                     "Hands level all the way"],
            "drill": ["Single-arm practice on the weaker side, then both arms together",
                      "Hold a light stick or towel between the hands to keep them level"],
            "setup": ["Face a mirror and watch both hands"],
            "easier": ["Slower tempo, smaller range"],
            "load": False},
    },
}

# Issues that apply to every exercise
GENERAL = {
    "rushing": {
        "name": "rushing the reps",
        "seen": "the reps were much quicker than typical correct reps",
        "why": "fast reps use momentum and leave little time to control the movement",
        "fix": ["Slow down: about 2 seconds up and 2-3 seconds down",
                "Pause briefly at the top and the bottom"],
        "cues": ["Slow down: 2 s up, 3 s down", "Own every inch"],
        "drill": ["Tempo reps counted out loud: '1, 2' up, '1, 2, 3' down"],
        "setup": ["Use a metronome app at 60 beats per minute"],
        "easier": ["Fewer reps at a slower tempo"],
        "load": False},
    "shaky": {
        "name": "shaky movement",
        "seen": "the arm shook during the rep",
        "why": "shaking usually means the weight is too heavy or the muscle is tired",
        "fix": ["Lower the weight", "Rest longer between sets (1-2 minutes)"],
        "cues": ["Lighter weight, steady arm", "Smooth and steady"],
        "drill": ["Short holds at the hardest point with a light weight"],
        "setup": ["Grip the weight firmly but not tightly"],
        "easier": ["Fewer reps per set, more sets"],
        "load": True},
    "jerky": {
        "name": "jerky movement",
        "seen": "the movement was less smooth than typical correct reps",
        "why": "smooth movement is a sign of good control",
        "fix": ["Move at an even speed, without pausing halfway",
                "Lower the weight if you cannot keep the movement even"],
        "cues": ["Even, smooth speed", "Slow and continuous"],
        "drill": ["Slow continuous reps with a light weight, no pauses"],
        "setup": ["Watch the movement in a mirror"],
        "easier": ["Lighter weight"],
        "load": True},
}

# Form checklist and progression per exercise
FORM = {
    "curl": {
        "checklist": ["Stand tall, feet hip-width, knees soft, stomach braced",
                      "Elbows by your sides; only the forearms move",
                      "Full range: straight arm at the bottom, forearm vertical at the top",
                      "2 seconds up, 3 seconds down"],
        "progress": "add one dumbbell step, or 2 more reps per set, keeping the same tempo",
    },
    "arm_abduction": {
        "checklist": ["Stand tall, shoulders down and back, long neck",
                      "Arm long with a soft, fixed elbow; thumb slightly up",
                      "Raise to shoulder height, not above",
                      "Body still: no leaning or shrugging",
                      "2 seconds up, 2 seconds down"],
        "progress": "add a light weight or band, or a 2-second hold at the top",
    },
    "arm_vw": {
        "checklist": ["Stand tall, stomach braced, ribs down",
                      "Reach fully overhead into the V",
                      "Pull the elbows down and back into the W and squeeze the shoulder blades",
                      "Both arms move together and level",
                      "2 seconds each way"],
        "progress": "add a 2-second hold in the W, then light weights or a band",
    },
}

# Target seconds (up, down)
TEMPO = {"curl": (2.0, 3.0), "arm_abduction": (2.0, 2.0), "arm_vw": (2.0, 2.0)}

# ---- Measurement checks: which numbers point to which issue ----

CHECKS = {
    "curl": [
        ("fast_lowering", "gyro_lower_vs_lift", "high", 2.0, 0.25),
        ("fast_lifting", "gyro_lower_vs_lift", "low", 2.5, 0.25),
        ("swing", "torso_lean_range", "high", 2.5, 0.5),
        ("swing", "trunk_lean3d_range", "high", 2.5, 0.5),
        ("swing", "gyro_peak_ratio", "high", 2.5, 0.2),
        ("elbow_drift", "upper_arm_range", "high", 2.5, 0.4),
        ("partial_range", "elbow_range", "low", 2.0, 0.15),
        ("partial_range", "accel_tilt_range", "low", 2.0, 0.15),
    ],
    "arm_abduction": [
        ("shrug", "shrug3d_min", "low", 2.0, 0.1),
        ("shrug", "shrug3d_range", "high", 2.5, 0.4),
        ("lean", "trunk_lean3d_max", "high", 2.5, 0.5),
        ("lean", "torso_lean_range", "high", 2.5, 0.5),
        ("lean", "shoulder_tilt3d_absmax", "high", 2.5, 0.5),
        ("bent_elbow", "elbow3d_min", "low", 2.5, 0.08),
        ("bent_elbow", "elbow_min", "low", 2.5, 0.08),
        ("partial_range", "upper_arm3d_max", "low", 2.0, 0.1),
        ("partial_range", "upper_arm_max", "low", 2.0, 0.1),
        ("partial_range", "accel_tilt_range", "low", 2.0, 0.15),
    ],
    "arm_vw": [
        ("lean", "trunk_lean3d_range", "high", 2.5, 0.5),
        ("lean", "torso_lean_range", "high", 2.5, 0.5),
        ("uneven_arms", "asym_upper_arm3d", "high", 2.5, 0.3),
        ("uneven_arms", "asym_elbow3d", "high", 2.5, 0.3),
        ("partial_range", "upper_arm_range", "low", 2.0, 0.15),
        ("partial_range", "upper_arm3d_range", "low", 2.0, 0.15),
    ],
}
GENERAL_CHECKS = [
    ("rushing", "duration_s", "low", 2.5, 0.25),
    ("shaky", "gyro_tremor_frac", "high", 3.0, 0.3),
    ("jerky", "gyro_sparc", "low", 3.0, 0.15),
]
MIN_FAULT_CONF = 0.4     # trust the fault model's guess above this


# ---- Per-rep coaching ----

def advice(exercise, issue):
    """Coaching text for an issue (exercise-specific, else general)."""
    found = COACHING.get(exercise, {}).get(issue) or GENERAL.get(issue)
    if found:
        return found
    return {"name": issue.replace("_", " "), "seen": "", "why": "",
            "fix": ["Follow the green arm in the feedback video"],
            "cues": ["Follow the green arm"], "drill": [], "setup": [], "easier": [],
            "load": False}


def check_rep(rep, reference, exercise):
    """[(issue, strength)] from measurements far from typical correct reps."""
    found = {}
    for issue, feature, direction, min_z, min_share in CHECKS.get(exercise, []) + GENERAL_CHECKS:
        ref = (reference or {}).get(feature)
        value = rep.get(feature)
        if ref is None or value is None or pd.isna(value):
            continue
        gap = value - ref["median"]
        z = gap / ref["scale"]
        if direction == "low":
            z, gap = -z, -gap
        if z >= min_z and gap >= min_share * max(abs(ref["median"]), 1e-6):
            found[issue] = max(found.get(issue, 0.0), float(z))
    return sorted(found.items(), key=lambda kv: -kv[1])


def rep_tempo(rep):
    """(seconds lifting, seconds lowering) of one rep, or None."""
    d, f = rep.get("duration_s"), rep.get("lift_fraction")
    if d is None or f is None or pd.isna(d) or pd.isna(f):
        return None
    return float(d * f), float(d * (1 - f))


def coach_rep(rep, reference, exercise, flagged, seen_before=0):
    """Main issue, all issues, focus cue and fix for one rep."""
    issues = [i for i, _ in check_rep(rep, reference, exercise)]
    guess = rep.get("fault_guess")
    if (flagged and isinstance(guess, str) and guess != "correct"
            and rep.get("fault_conf", 0) >= MIN_FAULT_CONF):
        issues = [guess] + [i for i in issues if i != guess]
    if not issues:
        return {"issue": "", "issues": [], "focus": "", "fix": ""}
    main = advice(exercise, issues[0])
    cues = main.get("cues") or ["Follow the green arm"]
    return {"issue": issues[0], "issues": issues, "focus": cues[seen_before % len(cues)],
            "fix": main["fix"][seen_before % len(main["fix"])]}


# ---- Session coaching plan ----

def coach_session(table, exercise, reference, threshold, flagged):
    """Coaching for every rep plus a plan for the next set."""
    # Coaching for each rep (cues rotate when an issue repeats)
    per_rep, times_seen = [], {}
    for (_, rep), f in zip(table.iterrows(), flagged):
        guess = rep.get("fault_guess")
        key = guess if isinstance(guess, str) else ""
        item = coach_rep(rep, reference, exercise, bool(f), times_seen.get(key, 0))
        if item["issue"]:
            times_seen[item["issue"]] = times_seen.get(item["issue"], 0) + 1
            item = coach_rep(rep, reference, exercise, bool(f),
                             times_seen[item["issue"]] - 1)
        per_rep.append(item)

    # The one or two issues to work on next
    n = len(table)
    counts = {}
    for item in per_rep:
        for issue in item["issues"]:
            counts[issue] = counts.get(issue, 0) + 1
    main_in_flagged = {item["issue"] for item, f in zip(per_rep, flagged) if f and item["issue"]}
    top = [i for i, c in sorted(counts.items(), key=lambda kv: -kv[1])
           if c >= max(2, 0.25 * n) or i in main_in_flagged][:2]

    # What went well
    lines = []
    flagged = np.asarray(flagged, bool)
    good = []
    if len(flagged) and not flagged.all():
        good.append(f"{int(n - flagged.sum())} of {n} reps looked correct")
    lines.append("What went well: " + (", ".join(good) if good else "you completed the set")
                 + _steady_tempo(table))

    # Main focus and what else to work on
    if not top:
        lines.append("Focus for your next set: keep the same form, same tempo.")
    for rank, issue in enumerate(top, 1):
        a = advice(exercise, issue)
        if rank == 1:
            lines.append(f"Main focus: {a['name']} ({counts[issue]} of {n} reps)")
            if a["seen"]:
                lines.append(f"    What happened: {a['seen']}.")
            if a["why"]:
                lines.append(f"    Why it matters: {a['why']}.")
            lines.append("    How to fix it:")
            lines += [f"      - {step}" for step in a["fix"]]
            lines.append("    Techniques to try:")
            lines += _techniques(a, per_kind=2)
        else:
            lines.append(f"Also work on: {a['name']} ({counts[issue]} of {n} reps)")
            lines.append(f"    Fix: {a['fix'][0]}.")
            lines += _techniques(a, per_kind=1)

    # Tempo, weight advice and the form checklist
    lines += _tempo_lines(table, exercise)
    lines += _load_lines(table, top, exercise, counts, n, flagged)
    form = FORM.get(exercise)
    if form:
        lines.append("Form checklist before your next set:")
        lines += [f"    [ ] {item}" for item in form["checklist"]]
    lines.append("Stop if anything hurts (pain, not effort), and check with your "
                 "physical therapist.")
    return per_rep, lines


# ---- Helpers for the plan ----

def _techniques(a, per_kind):
    """Cues, drills, setup changes and an easier version for one issue."""
    out = []
    labels = (("cues", "Think"), ("drill", "Drill"), ("setup", "Setup"),
              ("easier", "Easier version"))
    for key, label in labels:
        items = a.get(key) or []
        if key == "cues":
            if items:
                out.append(f"      {label}: " + " / ".join(f'"{c}"' for c in items[:3]))
            continue
        for item in items[:per_kind]:
            out.append(f"      {label}: {item}")
    return out


def _steady_tempo(table):
    """A 'steady tempo' note when rep times varied little."""
    d = table["duration_s"].dropna()
    if len(d) >= 3 and d.std() / max(d.mean(), 1e-6) < 0.15:
        return "; steady tempo from rep to rep"
    return ""


def _tempo_lines(table, exercise):
    """Measured seconds up and down against the target tempo."""
    tempos = [t for t in (rep_tempo(r) for _, r in table.iterrows()) if t]
    if not tempos:
        return []
    up = float(np.median([t[0] for t in tempos]))
    down = float(np.median([t[1] for t in tempos]))
    want_up, want_down = TEMPO.get(exercise, (2.0, 2.0))
    line = (f"Tempo: about {up:.1f} s up and {down:.1f} s down "
            f"(target {want_up:.0f} s up, {want_down:.0f} s down)")
    tips = []
    if down < 0.6 * want_down:
        tips.append("slow down the lowering (count it out loud)")
    if up < 0.5 * want_up:
        tips.append("lift more smoothly")
    if not tips and down >= 0.8 * want_down and up >= 0.5 * want_up:
        tips.append("good control")
    return [line + (f": {', '.join(tips)}." if tips else ".")]


def _load_lines(table, top, exercise, counts, n, flagged):
    """Weight advice: lower it for issues whose first fix is less weight (when they are in at least 30% of reps), shaking, or smoothness getting worse through the set (tiring); progress when every rep was clean."""
    load_issues = [i for i in top if advice(exercise, i)["load"]]
    reasons = [advice(exercise, i)["name"] for i in load_issues if counts[i] >= 0.3 * n]
    minor = [advice(exercise, i)["name"] for i in load_issues if counts[i] < 0.3 * n]
    smooth = "gyro_sparc" if table.get("gyro_sparc", pd.Series(dtype=float)).notna().sum() >= 4 \
        else "pose_sparc"
    tiring = False
    if len(table) >= 4 and smooth in table and table[smooth].notna().sum() >= 4:
        half = len(table) // 2
        tiring = table[smooth].iloc[half:].mean() < table[smooth].iloc[:half].mean() - 0.3
    if tiring:
        reasons.append("the movement got less smooth toward the end of the set (tiring)")
    if reasons:
        return [f"Weight: lower it by about 10-20% (one dumbbell step) for the next set, "
                f"because of {' and '.join(dict.fromkeys(reasons))}. Go back up once the "
                "reps look clean."]
    if minor:
        return [f"Weight: keep the same weight; if {' or '.join(minor)} shows up in "
                "more reps, lower it by one dumbbell step."]
    if not top and len(flagged) and not flagged.any() and not tiring:
        progress = FORM.get(exercise, {}).get("progress")
        if progress:
            return [f"Ready to progress: every rep was clean. Next time, {progress}."]
    return ["Weight: keep the same weight."]
