# Шаг 1. Прочитайте набор отзывов
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv('reviews.csv')
print(df.head(3))
print('Классы:', df['label'].value_counts().to_dict())
print('Слова:', df['text'].iloc[0].lower().split())
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.25,
    stratify=df['label'], random_state=42)

#Задание 1
examples = ['отличная игра', 'плохая игра',
            'не плохая игра', 'ну просто гениально зависает',
            'сплорфная игра, харвизм зашкаливает',      # мой позитив
            'противная хрустняга, всё зиблось',         # мой негатив
            'ну просто шедевр, ага, снова крашнулась']  # мой сарказм


# Шаг 2. Постройте конвейер
pipe = make_pipeline(TfidfVectorizer(ngram_range=(1,2)),
                     LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
print('Accuracy:', round(accuracy_score(y_test,pred),3))
print('Матрица:', confusion_matrix(y_test,pred,labels=[0,1]))
vec = pipe.named_steps['tfidfvectorizer']
print('Словарь:', len(vec.get_feature_names_out()))
print('Форма:', vec.transform(X_test).shape)

# Шаг 3. Испытайте на новых сообщениях
examples = ['отличная игра', 'плохая игра',
            'не плохая игра', 'ну просто гениально зависает']
for text, label, probs in zip(examples, pipe.predict(examples),
                              pipe.predict_proba(examples)):
    print(text, '->', label, 'p(1)=', round(probs[1],3))

# Задание 2. Слова или пары
X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    stratify=y_train, random_state=42)
print('Новая train:', len(X_tr2), '| validation:', len(X_val))

pipe11 = make_pipeline(TfidfVectorizer(ngram_range=(1,1)),
                       LogisticRegression(max_iter=1000, random_state=42))
pipe12 = make_pipeline(TfidfVectorizer(ngram_range=(1,2)),
                       LogisticRegression(max_iter=1000, random_state=42))

pipe11.fit(X_tr2, y_tr2)   # обе модели обучаются на одной и той же train
pipe12.fit(X_tr2, y_tr2)

acc11 = accuracy_score(y_val, pipe11.predict(X_val))
acc12 = accuracy_score(y_val, pipe12.predict(X_val))
print('Accuracy (1,1):', round(acc11, 3))
print('Accuracy (1,2):', round(acc12, 3))

phrase = ['не плохая игра']
print('Прогноз (1,1):', pipe11.predict(phrase)[0],
      'p(1)=', round(pipe11.predict_proba(phrase)[0][1], 3))
print('Прогноз (1,2):', pipe12.predict(phrase)[0],
      'p(1)=', round(pipe12.predict_proba(phrase)[0][1], 3))

# Задание 3. Слова вне словаря
matrix = vec.transform(['квазипиксель'])
print('Ненулевых признаков:', matrix.nnz)
print('Прогноз:', pipe.predict(['квазипиксель'])[0],
      'p(1)=', round(pipe.predict_proba(['квазипиксель'])[0][1], 3))

# Мини-челлендж
# Мой прогноз ДО запуска: модель скажет 1 (позитив),
# потому что слово «хорошая» перевесит короткое «не»
challenge = ['не хорошая игра']
print('Челлендж:', challenge[0], '->', pipe.predict(challenge)[0],
      'p(1)=', round(pipe.predict_proba(challenge)[0][1], 3))



