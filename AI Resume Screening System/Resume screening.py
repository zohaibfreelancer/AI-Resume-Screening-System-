import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# 1️⃣ Load Resume Dataset
# ----------------------------

df = pd.read_csv("Resumes.csv")

# ----------------------------
# 2️⃣ Take Job Description Input
# ----------------------------

print("Enter Job Description / Required Skills:")
job_description = input()

# ----------------------------
# 3️⃣ Combine Job Description with Resumes
# ----------------------------

documents = [job_description] + df["Resume_Text"].tolist()

# ----------------------------
# 4️⃣ Convert Text to Numerical Form (TF-IDF)
# ----------------------------

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# ----------------------------
# 5️⃣ Calculate Similarity Scores
# ----------------------------

similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

# ----------------------------
# 6️⃣ Add Scores to DataFrame
# ----------------------------

df["Match_Percentage"] = similarity_scores * 100

# ----------------------------
# 7️⃣ Sort by Highest Match
# ----------------------------

df = df.sort_values(by="Match_Percentage", ascending=False)

# ----------------------------
# 8️⃣ Display Top Candidates
# ----------------------------

print("\nTop Matching Candidates:\n")
for index, row in df.iterrows():
    print(f"Name: {row['Name']}")
    print(f"Match Score: {row['Match_Percentage']:.2f}%")
    print("-" * 40)