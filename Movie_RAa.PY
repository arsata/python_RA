import numpy as np
import pandas as pd

main_data = pd.read_csv(r'C:\Users\Admin\Downloads\extracted\IMDB_Dataset.csv')

print(main_data.columns)

#main_data_sen = pd.read_csv('C:\Users\Admin\Downloads\extracted\IMDB_Dataset.csv')
#print(main_data_sen.columns)
print("=== checking dataset ===")
print(f"total review count =  {len(main_data)}")
print("\nsentiment = ")
print(main_data['sentiment'].value_counts())


main_data['word_count'] = main_data['review'].str.split().str.len()


# طول نظرات 
print("\n=== Comment len statistics : ===")
print(main_data['word_count'].describe())

# مقایسه طول نظرات مثبت و منفی
positive_stats = main_data[main_data['sentiment'] == 'positive']['word_count'].describe()
negative_stats = main_data[main_data['sentiment'] == 'negative']['word_count'].describe()

print("\n=== positive_stats : ===")
print(positive_stats)
print("\n=== negative_stats :  ===")
print(negative_stats)

# 6. محاسبه نسبت احساسات
sentiment_ratio = main_data['sentiment'].value_counts(normalize=True)
print("\n=== Sentiment ratio :  ===")
print(sentiment_ratio)

# 7. استخراج کلمات پرتکرار (بدون پیش‌پردازش)
def get_top_words(text_series, top_n=10):
    # ادغام همه نظرات در یک رشته
    all_text = ' '.join(text_series)
    # تقسیم به کلمات
    words = all_text.split()
    # تبدیل به Series و شمارش فراوانی
    word_series = pd.Series(words)
    return word_series.value_counts().head(top_n)

print("\n=== Frequent words in positive comments :  ===")
print(get_top_words(main_data[main_data['sentiment'] == 'positive']['review']))

print("\n=== Frequent words in negative comments===")
print(get_top_words(main_data[main_data['sentiment'] == 'negative']['review']))

# 8. نمونه نظرات (اولین 100 کاراکتر)
print("\n=== Examples of positive comments  : ===")
print(main_data[main_data['sentiment'] == 'positive']['review'].iloc[7][:100] + "...")

print("\n=== Examples of negative comments :  ===")
print(main_data[main_data['sentiment'] == 'negative']['review'].iloc[7][:100] + "...")

 #4. آمار توصیفی طول نظرا

