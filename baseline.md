# Baseline – Dummy Arm Watch

<div dir="rtl">

**מה חוזים:** את הפיגור של הכתף במעלות, העמודה `shoulder_lift_lag`. זו רגרסיה.

**איך בודקים:** חמישה קיפולים לפי הרצה (`GroupKFold`). הרצה שלמה נמצאת תמיד או באימון או בבדיקה, אף פעם לא בשניהם.

**המדד:** MAE, הטעות הממוצעת במעלות. בודקים אותו פעמיים: על כל השורות, וגם רק כשהכתף זזה.

**ה-baseline:** הממוצע של ה-y, כניחוש קבוע לכל שורה. זה מה שהגדרת M2 מבקשת.

</div>

| guess | MAE, all rows (°) | MAE, while the shoulder moves (°) |
|---|---|---|
| **mean of y = 0.38° (the baseline)** | **0.49** | **1.35** |
| median of y = 0.05° | 0.34 | 1.65 |
| straight line on \|command speed\| (signal check) | 0.20 | 0.63 |

"While the shoulder moves" = \|command speed\| ≥ 1°/s, 17% of the rows. Data: `data/dummy_arm_clean.parquet`, 89,587 rows, 45 runs.

<div dir="rtl">

**מה M3 צריך לנצח:** את ה-baseline, וגם את הקו הישר. מודל שלא יורד מתחת לקו הישר לא מוסיף כלום על פיצ'ר אחד.

**מה לא נכנס למודל (דליפה):** העומס והזרם של הכתף, והמיקום הנמדד. הם נמדדים באותו רגע ונובעים מהפיגור עצמו. נכנסים רק הפקודות והמהירויות שלהן.

**איך משחזרים:** הסעיף האחרון ב-`m2_eda.ipynb`.

</div>
