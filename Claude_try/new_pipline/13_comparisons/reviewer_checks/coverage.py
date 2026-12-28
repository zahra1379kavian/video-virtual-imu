"""8. Audit recording and feature coverage before considering a retest ceiling."""

import pandas as pd
import study

from review_data import K, paired, save


def coverage():
    cat = study.cohort()
    people = paired()
    assert cat.real_aligned_imu.notna().all()
    rows = []
    for (task, condition), t in cat.groupby(["task", "condition"]):
        recs = t.groupby("subject").real_aligned_imu.nunique()
        c = t.groupby("subject").size()
        part = people[people.task.eq(task) & people.condition.eq(condition)]
        repeat = part.groupby(K).clips.agg(lambda v: v.ge(2).sum())
        rows.append(
            {
                "task": task,
                "condition": condition,
                "participants": len(recs),
                "clips": len(t),
                "people_multiple_clips": c.ge(2).sum(),
                "max_clips": c.max(),
                "people_multiple_worn_recordings": recs.ge(2).sum(),
                "keys": len(repeat),
                "min_people_repeat_key": repeat.min(),
                "max_people_repeat_key": repeat.max(),
                "keys_with_10_repeats": repeat.ge(10).sum(),
            }
        )
    df = pd.DataFrame(rows)
    assert df.people_multiple_worn_recordings.eq(0).all()
    assert df.loc[df.task.ne("walk"), "keys_with_10_repeats"].sum() == 0
    save(df, "08_retest_coverage")
    print(df.to_string(index=False))


if __name__ == "__main__":
    coverage()
