import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib

def trainModel(csv_file, model_file):
    data = pd.read_csv(csv_file, header=None)
    data = data.dropna() 
    data.to_csv('asl_data_clean.csv', index=False, header=False)

    x = data.iloc[:, :-1]  
    y = data.iloc[:, -1]   

    xTrain, xTest, yTrain, yTest = train_test_split(x, y, stratify=y, 
                                                test_size=0.2, random_state=42)

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(xTrain, yTrain)

    accuracy = model.score(xTest, yTest)
    print(f"Model trained with {accuracy*100:.2f}% accuracy")

    joblib.dump(model, model_file)
    print(f"Model saved as '{model_file}'")

    return accuracy

def main():
    csvFile = 'asl_data.csv'
    modelFile = 'asl_knn_model.pkl'
    trainModel(csvFile, modelFile)


if __name__ == '__main__':
    main()