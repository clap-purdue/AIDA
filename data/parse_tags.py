from bs4 import BeautifulSoup
import pandas as pd

"""
The writingno column represents the order of writing within individual learners 
The lvno column shows the level number, in which Englishtown Levels and Units are combined. 
The prof column shows the overall proficiency of the learner (by-learner mean of lvno)
The error tagged column displays whether error annotation is present in the writing.
"""

df1 = pd.read_csv("ef2_tbc.csv")

error_taged = df1[df1['error.tagged'] == True]
text = ''.join(error_taged['text'].to_list())


def parse(texts):
    soup = BeautifulSoup(texts, "html.parser")
    change_tags = soup.find_all("change")
    parsed_data = []
    for i, change in enumerate(change_tags):
        selection = change.find("selection").text if change.find("selection") else ""
        symbol = change.find("symbol").text if change.find("symbol") else ""
        correction = change.find("correct").text if change.find("correct") else ""
        parsed_data.append({
            "ID": i + 1,
            "Error": selection.strip(),
            "Correction": correction.strip(),
            "Tag": symbol.strip(),
        })

    df = pd.DataFrame(parsed_data)
    df.to_csv("parsed_errors.csv", index=False)
    return df


def tag_counts(df, xlsx_path="counts.xlsx", sheet_name="Tag Counts"):
    counts = (
        df["Tag"]
        .value_counts()
        .rename_axis("Tag")
        .reset_index(name="Count")
        .sort_values(["Count", "Tag"], ascending=[False, True])
    )
    counts.to_excel(xlsx_path, sheet_name=sheet_name, index=False)
    return counts


errors_df = parse(text)
tag_counts(errors_df)



