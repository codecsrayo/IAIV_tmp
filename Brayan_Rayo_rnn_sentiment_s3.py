import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt

def main():
    # ==========================================
    # 1. Preparación de Datos (Usando DataFrame)
    # ==========================================
    # Definir diccionario de datos
    url = "https://raw.githubusercontent.com/bestvater/misc/master/IMDB%20Dataset.csv"

    df = pd.read_csv(url, nrows=1000)

    # Renombrar columnas para que coincidan con el formato esperado
    df = df.rename(columns={"review": "text", "sentiment": "label"})

    # Mapear etiquetas a enteros
    df['label'] = df['label'].map({'positive': 1, 'negative': 0}) 

    print("Data Preview:")
    print(df.head())

    # ==========================================
    # 1.1 Visualización de Datos
    # ==========================================
    # Distribución de Clases
    plt.figure(figsize=(6, 4))
    df['label'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Class Distribution (Positive vs Negative)')
    plt.xlabel('Sentiment (1=Positive, 0=Negative)')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.savefig('class_distribution.png')
    print("Class distribution plot saved as 'class_distribution.png'")

    # Distribución de Longitud de Reseñas
    df['length'] = df['text'].apply(lambda x: len(x.split()))
    plt.figure(figsize=(8, 5))
    plt.hist(df['length'], bins=30, color='purple', alpha=0.7)
    plt.title('Review Length Distribution')
    plt.xlabel('Number of Words')
    plt.ylabel('Frequency')
    plt.savefig('review_length_distribution.png')
    print("Review length distribution plot saved as 'review_length_distribution.png'")

    # Construir vocabulario con tokens especiales
    word_to_ix = {"<UNK>": 0}  # Unknown token for OOV words
    for sentence in df["text"]:
        for word in sentence.split():
            if word not in word_to_ix:
                word_to_ix[word] = len(word_to_ix)

    VOCAB_SIZE = len(word_to_ix)
    NUM_LABELS = 2 # Positive, Negative
    
    print(f"\nVocabulary size: {VOCAB_SIZE}")

    # Función auxiliar para convertir una oración a un tensor de índices
    def prepare_sequence(seq, to_ix):
        # Usar .get() con valor predeterminado para palabras desconocidas
        # Manejar caso donde las palabras podrían no estar en el vocabulario
        idxs = []
        for w in seq.split():
            if w in to_ix:
                idxs.append(to_ix[w])
            else:
                idxs.append(to_ix["<UNK>"])
        return torch.tensor(idxs, dtype=torch.long)

    # ==========================================
    # 2. Definición del Modelo RNN
    # ==========================================
    class SentimentRNN(nn.Module):
        def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
            super(SentimentRNN, self).__init__()
            # Capa de embedding: Convierte índices de palabras en vectores densos
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            
            # Capa RNN: Procesa la secuencia de embeddings
            # batch_first=True significa que la forma de entrada es (lote, secuencia, característica)
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
            
            # Capa completamente conectada: Mapea el estado oculto final a las clases de salida
            self.fc = nn.Linear(hidden_dim, output_dim)
            
            # LogSoftmax para probabilidades de salida (se combina con NLLLoss más adelante)
            self.softmax = nn.LogSoftmax(dim=1)

        def forward(self, x):
            # forma de x: (tamaño_lote, longitud_secuencia) -> aquí procesamos uno por uno por simplicidad
            # Incrustar la secuencia de entrada
            # forma: (longitud_secuencia, dim_embedding)
            embeds = self.embedding(x)
            
            # Añadir dimensión de lote: (1, longitud_secuencia, dim_embedding)
            embeds = embeds.view(1, -1, embeds.size(1))
            
            # Pasar por la RNN
            # out shape: (1, seq_length, hidden_dim)
            # hidden shape: (1, 1, hidden_dim) -> final hidden state
            out, hidden = self.rnn(embeds)
            
            # Usamos el estado oculto del último paso de tiempo
            # shape: (1, hidden_dim)
            hidden = hidden.view(1, -1)
            
            # Pasar por la capa completamente conectada
            # shape: (1, output_dim)
            output = self.fc(hidden)
            
            # Aplicar LogSoftmax
            return self.softmax(output)

    # ==========================================
    # 3. Configuración del Modelo
    # ==========================================
    EMBED_DIM = 10
    HIDDEN_DIM = 16
    OUTPUT_DIM = NUM_LABELS

    # Inicializar el modelo
    model = SentimentRNN(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, OUTPUT_DIM)

    # Función de pérdida y optimizador
    loss_function = nn.NLLLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    # Mostrar resumen del modelo
    print("\nArchitecture of the RNN:")
    print(model)

    # ==========================================
    # 4. Bucle de Entrenamiento con Visualización
    # ==========================================
    print("\nStarting Training...")
    EPOCHS = 20
    loss_history = []

    for epoch in range(EPOCHS):
        total_loss = 0
        # Iterar sobre las filas del DataFrame
        for index, row in df.iterrows():
            sentence = row['text']
            label = row['label']
            
            # Paso 1. Preparar entradas
            sentence_in = prepare_sequence(sentence, word_to_ix)
            target = torch.tensor([label], dtype=torch.long)

            # Paso 2. Reiniciar gradientes
            model.zero_grad()

            # Paso 3. Paso hacia adelante
            tag_scores = model(sentence_in)

            # Paso 4. Calcular pérdida
            loss = loss_function(tag_scores, target)

            # Paso 5. Retropropagación y actualización
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(df)
        loss_history.append(avg_loss)
        
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

    # Graficando la Pérdida
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, EPOCHS + 1), loss_history, marker='o', linestyle='-', color='b')
    plt.title('Training Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig('loss_plot.png')
    print("\nLoss plot saved as 'loss_plot.png'")

    # ==========================================
    # 5. Pruebas / Predicción
    # ==========================================
    print("\nTesting...")
    with torch.no_grad():
        test_sentence = "I love this product"
        inputs = prepare_sequence(test_sentence, word_to_ix)
        tag_scores = model(inputs)
        predicted_idx = torch.argmax(tag_scores).item()
        sentiment = "Positive" if predicted_idx == 1 else "Negative"
        print(f"Sentence: '{test_sentence}' -> Prediction: {sentiment}")

        test_sentence_2 = "this is terrible"
        inputs_2 = prepare_sequence(test_sentence_2, word_to_ix)
        tag_scores_2 = model(inputs_2)
        predicted_idx_2 = torch.argmax(tag_scores_2).item()
        sentiment_2 = "Positive" if predicted_idx_2 == 1 else "Negative"
        print(f"Sentence: '{test_sentence_2}' -> Prediction: {sentiment_2}")
        
        # Test with sentence containing unknown words
        test_sentence_3 = "this movie is absolutely amazing"
        inputs_3 = prepare_sequence(test_sentence_3, word_to_ix)
        tag_scores_3 = model(inputs_3)
        predicted_idx_3 = torch.argmax(tag_scores_3).item()
        sentiment_3 = "Positive" if predicted_idx_3 == 1 else "Negative"
        print(f"Sentence: '{test_sentence_3}' -> Prediction: {sentiment_3}")


if __name__ == "__main__":
    main()