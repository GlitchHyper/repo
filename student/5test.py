import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from keras.models import Sequential
from keras.layers import Dense

# Step 1: Load dataset from CSV
# Replace 'your_dataset.csv' with your actual file name/path
df = pd.read_csv('SCOA_A5.csv')

# Step 2: Create Target column (1 if next day's Close > today's Close, else 0)
df['Target'] = np.where(df['close'].shift(-1) > df['close'], 1, 0)

# Step 3: Select features (ignoring 'Name' column)
features = df[['open', 'high', 'low', 'close', 'volume']]

# Step 4: Normalize features
scaler = MinMaxScaler()
X = scaler.fit_transform(features)
y = df['Target'].values

# Step 5: Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Step 6: Build ANN model
model = Sequential()
model.add(Dense(64, input_dim=5, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

# Step 7: Evaluate model
y_pred = (model.predict(X_test) > 0.5).astype("int32")
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print("Confusion Matrix:")
print(conf_matrix)















# # ---------------------------------------------------------
# # ARTIFICIAL NEURAL NETWORK (ANN) FOR STOCK MOVEMENT PREDICTION
# # ---------------------------------------------------------
# # This code predicts whether the next day's stock closing price will
# # go UP (1) or DOWN (0) using a simple neural network model.
# # ---------------------------------------------------------

# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, confusion_matrix
# from keras.models import Sequential
# from keras.layers import Dense

# # ---------------------------------------------------------
# # STEP 1: LOAD THE DATASET
# # ---------------------------------------------------------
# # The dataset contains stock prices with columns like:
# # open, high, low, close, volume
# df = pd.read_csv('SCOA_A5.csv')

# # ---------------------------------------------------------
# # STEP 2: CREATE TARGET COLUMN
# # ---------------------------------------------------------
# # Target = 1  → next day's closing price is higher than today's
# # Target = 0  → next day's closing price is lower or equal
# # We use shift(-1) to compare today's close with next day's close.
# df['Target'] = np.where(df['close'].shift(-1) > df['close'], 1, 0)

# # ---------------------------------------------------------
# # STEP 3: SELECT FEATURES (INPUT VARIABLES)
# # ---------------------------------------------------------
# # These 5 features are used as inputs to the ANN.
# features = df[['open', 'high', 'low', 'close', 'volume']]

# # ---------------------------------------------------------
# # STEP 4: NORMALIZE THE FEATURES (0 to 1 RANGE)
# # ---------------------------------------------------------
# # Neural networks work better when input values are scaled.
# scaler = MinMaxScaler()
# X = scaler.fit_transform(features)
# y = df['Target'].values  # Target values (0 or 1)

# # ---------------------------------------------------------
# # STEP 5: TRAIN-TEST SPLIT
# # ---------------------------------------------------------
# # 80% of data → training
# # 20% of data → testing
# # shuffle=False keeps the time-series order intact.
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, shuffle=False
# )

# # ---------------------------------------------------------
# # STEP 6: BUILD ANN MODEL
# # ---------------------------------------------------------
# # We create a simple feed-forward neural network:
# # Layer 1: 64 neurons, ReLU activation
# # Layer 2: 32 neurons, ReLU activation
# # Output Layer: 1 neuron, Sigmoid (gives probability 0–1)
# model = Sequential()
# model.add(Dense(64, input_dim=5, activation='relu'))
# model.add(Dense(32, activation='relu'))
# model.add(Dense(1, activation='sigmoid'))

# # Compile the model using:
# # - binary_crossentropy (because target is 0/1)
# # - Adam optimizer (fast, efficient)
# # - accuracy metric
# model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# # Train the model for 10 epochs
# model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

# # ---------------------------------------------------------
# # STEP 7: MODEL EVALUATION
# # ---------------------------------------------------------
# # Predict values on test set.
# # Values > 0.5 are classified as class 1, else class 0.
# y_pred = (model.predict(X_test) > 0.5).astype("int32")

# # Calculate accuracy
# accuracy = accuracy_score(y_test, y_pred)

# # Confusion matrix gives:
# # [TP, FN]
# # [FP, TN]
# conf_matrix = confusion_matrix(y_test, y_pred)

# print(f"Accuracy: {accuracy:.2f}")
# print("Confusion Matrix:")
# print(conf_matrix)
