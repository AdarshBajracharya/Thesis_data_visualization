import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def smart_rename(df):
    rename_rules = {
        'comfortable': 'Comfort_Using_VR',
        'satisfied': 'Satisfaction',
        'useful': 'Usefulness',
        'improve': 'Improvement',
        'sessions attended': 'Sessions_Attended',
        'number of vr therapy sessions': 'Sessions_Attended',
        'age': 'Age_Group',
        'anxious': 'Anxiety_Change',
        'decrease': 'Fear_Decrease',
        'confident': 'Confidence_After'
    }
    new_cols = {}
    used_new_names = set()

    for col in df.columns:
        lower_col = col.lower().strip()
        matched = False
        for keyword, new_name in rename_rules.items():
            if keyword in lower_col and new_name not in used_new_names:
                new_cols[col] = new_name
                used_new_names.add(new_name)
                matched = True
                break
        if not matched:
            new_cols[col] = col.strip()

    df.rename(columns=new_cols, inplace=True)
    df = df.loc[:, ~df.columns.duplicated()]
    print("Renamed columns:", new_cols)
    return df


file_path = "data_acrophobia.csv" 
df = pd.read_csv(file_path)

print("\nOriginal columns from CSV:")
for i, col in enumerate(df.columns, 1):
    print(f"{i}: '{col}'")


df = smart_rename(df)
print("\nFirst 5 rows after cleaning:")
print(df.head())
print("\nColumns after cleaning:", df.columns.tolist())


def map_to_numeric(series):
    unique_vals = sorted(series.dropna().unique())
    mapping = {v: i+1 for i, v in enumerate(unique_vals)}
    return series.map(mapping), mapping

cat_for_numeric = ['Satisfaction', 'Comfort_Using_VR', 'Anxiety_Change', 'Fear_Decrease', 'Confidence_After', 'Sessions_Attended']

for col in cat_for_numeric:
    if col in df.columns and df[col].dtype == 'object':
        df[col + "_num"], mapping = map_to_numeric(df[col])
        print(f"Mapping for {col}: {mapping}")


sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["axes.labelsize"] = 14


if {"Comfort_Using_VR", "Satisfaction"}.issubset(df.columns):
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="Comfort_Using_VR", hue="Satisfaction", palette="coolwarm")
    plt.title("Comfort Using VR vs Satisfaction")
    plt.xticks(rotation=45)
    plt.legend(title="Satisfaction", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) > 1:
    plt.figure(figsize=(10, 8))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap (Numeric Variables)")
    plt.tight_layout()
    plt.show()


if {"Sessions_Attended_num", "Satisfaction_num"}.issubset(df.columns):
    plt.figure(figsize=(10, 6))
    sns.regplot(
        data=df,
        x="Sessions_Attended_num",
        y="Satisfaction_num",
        scatter_kws={"s": 80, "alpha": 0.7},
        line_kws={"color": "red"},
        ci=95
    )
    plt.title("Regression: Sessions Attended vs Satisfaction")
    plt.xlabel("Sessions Attended (Numeric)")
    plt.ylabel("Satisfaction (Numeric)")
    plt.tight_layout()
    plt.show()

if {"Anxiety_Change_num", "Fear_Decrease_num"}.issubset(df.columns):
    plt.figure(figsize=(10, 6))
    sns.regplot(
        data=df,
        x="Anxiety_Change_num",
        y="Fear_Decrease_num",
        scatter_kws={"s": 80, "alpha": 0.7},
        line_kws={"color": "green"},
        ci=95
    )
    plt.title("Regression: Anxiety Change vs Fear Decrease")
    plt.xlabel("Anxiety Change (Numeric)")
    plt.ylabel("Fear Decrease (Numeric)")
    plt.tight_layout()
    plt.show()


if "Confidence_After" in df.columns:
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="Confidence_After", color="skyblue")
    plt.title("Confidence After VR Therapy")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

if "Would you recommend this therapy to others with acrophobia?" in df.columns:
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="Would you recommend this therapy to others with acrophobia?", color="mediumseagreen")
    plt.title("Recommendation Rate")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


if len(numeric_cols) >= 2:
    hue_col = None
    if "Comfort_Using_VR" in df.columns:
        hue_col = "Comfort_Using_VR"
    
    pairplot_kwargs = dict(
        diag_kind="kde",
        corner=True,
        plot_kws={"alpha": 0.6, "s": 50, "edgecolor": "k", "linewidth": 0.5},
        height=3.5,
        aspect=1
    )
    
    if hue_col:
        pairplot_kwargs["hue"] = hue_col
        pairplot_kwargs["palette"] = "Set2"
    
    g = sns.pairplot(df[numeric_cols + ([hue_col] if hue_col else [])], **pairplot_kwargs)
    g.fig.suptitle("Pairwise Relationships Among Numeric Variables", y=1.02, fontsize=18)
    
    for ax in g.axes.flatten():
        if ax is not None:
            ax.tick_params(axis='x', rotation=45)
            ax.tick_params(axis='y', rotation=0)
    
    plt.show()



if {"Comfort_Using_VR", "Anxiety_Change_num"}.issubset(df.columns):
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="Comfort_Using_VR", y="Anxiety_Change_num", palette="Set2")
    sns.stripplot(data=df, x="Comfort_Using_VR", y="Anxiety_Change_num", color="black", alpha=0.5)
    plt.title("Anxiety Change by Comfort Level Using VR")
    plt.xticks(rotation=45)
    plt.xlabel("Comfort Using VR")
    plt.ylabel("Anxiety Change (Numeric)")
    plt.tight_layout()
    plt.show()
