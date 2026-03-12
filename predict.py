import pickle

model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

news = input("Enter news headline: ")

news_vec = vectorizer.transform([news])

prediction = model.predict(news_vec)

print("Prediction:", prediction[0])
