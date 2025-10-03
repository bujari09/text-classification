import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud


def run_exploratory_analysis(df, text_column="text", label_column="label"):
    """
    Perform basic exploratory analysis on the dataset.

    Args:
        df (pd.DataFrame): The dataset
        text_column (str): Name of the column containing text
        label_column (str): Name of the column containing labels
    """

    print("\n--- Exploratory Analysis ---\n")

    # Number of samples per category
    category_counts = df[label_column].value_counts()
    print("Number of samples per category:\n", category_counts)

    # Plot class distribution
    plt.figure(figsize=(8, 5))
    sns.barplot(x=category_counts.index, y=category_counts.values, palette="Blues")
    plt.title("Number of Samples per Category")
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.show()

    all_words = " ".join(df[text_column].astype(str)).split()
    most_common_words = Counter(all_words).most_common(20)
    print("\nMost frequent words:\n", most_common_words)

    # WordCloud
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(all_words))
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud of Dataset")
    plt.show()
