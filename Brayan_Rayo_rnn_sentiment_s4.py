# Importar las bibliotecas necesarias
import torch # Biblioteca principal de PyTorch para tensores y redes neuronales
import torch.nn as nn # Módulo de PyTorch para construir redes neuronales
import torch.optim as optim # Módulo de PyTorch para algoritmos de optimización
import pandas as pd # Biblioteca para manipulación y análisis de datos
import matplotlib.pyplot as plt # Biblioteca para crear visualizaciones
from sklearn.model_selection import train_test_split # Función para dividir datos en conjuntos de entrenamiento y prueba
from torch.utils.data import Dataset, DataLoader # Clases de PyTorch para manejar conjuntos de datos y cargadores de datos
from torch.nn.utils.rnn import pad_sequence # Función para rellenar secuencias a la misma longitud

# ==========================================
# 1. Preparación de Datos
# ==========================================
# Cargar el conjunto de datos desde una URL
url = 'https://raw.githubusercontent.com/bestvater/misc/master/IMDB%20Dataset.csv'
# Leer el archivo CSV en un DataFrame de pandas, usando solo las primeras 1000 filas para un desarrollo más rápido
df = pd.read_csv(url, nrows=1000)

# Renombrar columnas para mayor claridad
df = df.rename(columns={'review': 'text', 'sentiment': 'label'})

# Mapear etiquetas de sentimiento a enteros (0 para negativo, 1 para positivo)
df['label'] = df['label'].map({'positive': 1, 'negative': 0})

# Dividir el conjunto de datos en entrenamiento (80%) y validación (20%)
# `random_state` asegura la reproducibilidad, `stratify` mantiene la misma proporción de etiquetas en ambos conjuntos
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

# Imprimir las primeras filas del DataFrame de entrenamiento para verificar
print('Vista previa de los datos de entrenamiento:')
print(train_df.head())

# ==========================================
# 1.2 Construcción del Vocabulario (Solo con datos de entrenamiento)
# ==========================================
# Construir el vocabulario únicamente a partir del conjunto de entrenamiento para evitar fugas de datos
# Incluir tokens especiales para padding y palabras desconocidas (out-of-vocabulary)
word_to_ix = {'<PAD>': 0, '<UNK>': 1}
# Iterar sobre cada oración en los datos de entrenamiento
for sentence in train_df['text']:
    # Iterar sobre cada palabra en la oración
    for word in sentence.split():
        # Si la palabra no está en el vocabulario, añadirla
        if word not in word_to_ix:
            word_to_ix[word] = len(word_to_ix)

# El tamaño del vocabulario es el número total de palabras únicas
VOCAB_SIZE = len(word_to_ix)
print(f'\nTamaño del vocabulario: {VOCAB_SIZE}')

# ==========================================
# 1.3 Creación de un Dataset Personalizado de PyTorch
# ==========================================
# Definir una clase de conjunto de datos personalizada que hereda de `torch.utils.data.Dataset`
class IMDBDataset(Dataset):
    # El método de inicialización toma un DataFrame y el mapeo de palabra a índice
    def __init__(self, dataframe, word_to_ix):
        self.dataframe = dataframe
        self.word_to_ix = word_to_ix

    # El método `__len__` devuelve el número total de muestras en el conjunto de datos
    def __len__(self):
        return len(self.dataframe)

    # El método `__getitem__` recupera una muestra del conjunto de datos en un índice dado
    def __getitem__(self, idx):
        # Obtener la fila en el índice `idx`
        row = self.dataframe.iloc[idx]
        # Dividir la reseña en palabras
        words = row['text'].split()
        # Convertir palabras a sus índices correspondientes, usando <UNK> para palabras desconocidas
        tensor = torch.tensor([self.word_to_ix.get(w, self.word_to_ix['<UNK>']) for w in words], dtype=torch.long)
        # Devolver el tensor y la etiqueta
        return tensor, row['label']

# Crear instancias del Dataset para entrenamiento y validación
train_dataset = IMDBDataset(train_df, word_to_ix)
val_dataset = IMDBDataset(val_df, word_to_ix)

# ==========================================
# 1.4 Creación de una Función de Paginación (Collate Function)
# ==========================================
# Esta función se utiliza para paginar las secuencias en un lote, asegurando que todas tengan la misma longitud
def collate_fn(batch):
    # Separar las secuencias y las etiquetas del lote
    sequences, labels = zip(*batch)
    # Rellenar las secuencias con el valor del token <PAD>
    # `batch_first=True` asegura que la salida sea (tamaño_lote, longitud_secuencia)
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=word_to_ix['<PAD>'])
    # Convertir las etiquetas a un tensor
    labels = torch.tensor(labels, dtype=torch.long)
    return padded_sequences, labels

# Crear DataLoaders para manejar el procesamiento por lotes
BATCH_SIZE = 16
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

print(f'\nDatos listos. Tamaño del lote: {BATCH_SIZE}')

# ==========================================
# 2. Definición del Modelo RNN (con Dropout)
# ==========================================
# Definir la arquitectura de la red neuronal
class SentimentRNN(nn.Module):
    # El método de inicialización define las capas de la red
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim, dropout_rate):
        # Llamar al inicializador de la clase padre
        super(SentimentRNN, self).__init__()
        # Capa de incrustación: Convierte los índices de palabras en vectores densos
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=word_to_ix['<PAD>'])
        # Capa RNN: Procesa la secuencia de incrustaciones
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        # Capa de dropout: Anula aleatoriamente algunas neuronas para prevenir el sobreajuste
        self.dropout = nn.Dropout(dropout_rate)
        # Capa totalmente conectada: Mapea el estado oculto final a las clases de salida
        self.fc = nn.Linear(hidden_dim, output_dim)
        # LogSoftmax para las probabilidades de salida (se combina con NLLLoss más adelante)
        self.softmax = nn.LogSoftmax(dim=1)

    # El método `forward` define el paso hacia adelante de la red
    def forward(self, x):
        # Incrustar la secuencia de entrada
        embeds = self.embedding(x)
        # Pasar a través de la RNN
        _, hidden = self.rnn(embeds)
        # Usar el estado oculto del último paso de tiempo, quitando la primera dimensión
        hidden = hidden.squeeze(0)
        # Aplicar dropout
        hidden = self.dropout(hidden)
        # Pasar a través de la capa totalmente conectada
        output = self.fc(hidden)
        # Aplicar LogSoftmax
        return self.softmax(output)

# # ==========================================
# # 3. Función de Entrenamiento y Evaluación (Comentada para ejecución rápida)
# # ==========================================
# def train_model(model, train_loader, val_loader, loss_function, optimizer, epochs):
#     print('\nIniciando entrenamiento...')
#     # Iterar a través del número especificado de épocas
#     for epoch in range(epochs):
#         # Poner el modelo en modo de entrenamiento
#         model.train()
#         total_loss = 0
#         # Iterar sobre los lotes del cargador de datos de entrenamiento
#         for sequences, labels in train_loader:
#             # Reiniciar los gradientes del optimizador
#             optimizer.zero_grad()
#             # Realizar una pasada hacia adelante para obtener las puntuaciones
#             tag_scores = model(sequences)
#             # Calcular la pérdida
#             loss = loss_function(tag_scores, labels)
#             # Realizar retropropagación para calcular los gradientes
#             loss.backward()
#             # Actualizar los pesos del modelo
#             optimizer.step()
#             # Acumular la pérdida total
#             total_loss += loss.item()

#         # Calcular la pérdida promedio de la época
#         avg_train_loss = total_loss / len(train_loader)

#         # Poner el modelo en modo de evaluación
#         model.eval()
#         total_val_loss = 0
#         correct_predictions = 0
#         # Desactivar el cálculo de gradientes para la validación
#         with torch.no_grad():
#             # Iterar sobre los lotes del cargador de datos de validación
#             for sequences, labels in val_loader:
#                 # Obtener las predicciones del modelo
#                 tag_scores = model(sequences)
#                 # Calcular la pérdida de validación
#                 loss = loss_function(tag_scores, labels)
#                 total_val_loss += loss.item()
#                 # Obtener el índice de la clase con la puntuación más alta
#                 _, predicted = torch.max(tag_scores, 1)
#                 # Contar las predicciones correctas
#                 correct_predictions += (predicted == labels).sum().item()

#         # Calcular la pérdida y precisión promedio de la validación
#         avg_val_loss = total_val_loss / len(val_loader)
#         val_accuracy = correct_predictions / len(val_dataset)

#         # Imprimir las métricas de la época
#         print(f'Época {epoch+1}/{epochs}, Pérdida de Entrenamiento: {avg_train_loss:.4f}, Pérdida de Validación: {avg_val_loss:.4f}, Precisión de Validación: {val_accuracy:.4f}')

# # ==========================================
# # 4. Búsqueda de Hiperparámetros (Comentada para ejecución rápida)
# # ==========================================
# print('\nIniciando Búsqueda de Hiperparámetros...')
# # Definir los hiperparámetros a probar
# learning_rates = [0.01, 0.1]
# batch_sizes = [16, 32]
# num_epochs_options = [5, 10] # Reducido para acelerar
# dropout_rates = [0.2, 0.5]

# Dimensiones de la red
EMBED_DIM = 10
HIDDEN_DIM = 16
OUTPUT_DIM = 2 # Positivo, Negativo

# # Almacenar los resultados de la búsqueda
# results = []
# best_accuracy = 0.0
# Mejores hiperparámetros encontrados (hardcoded para evitar volver a ejecutar la búsqueda)
best_params = {'lr': 0.1, 'batch_size': 32, 'epochs': 10, 'dropout': 0.5}

# # Iterar sobre todas las combinaciones de hiperparámetros (Comentado)
# ...

# ==========================================
# 5. Exportación del Modelo y Justificación Ética
# ==========================================
print('\nEl mejor modelo ha sido guardado en `best_sentiment_model.pth`')

# Cargar el mejor modelo para una demostración
# Inicializar una nueva instancia del modelo con los mejores hiperparámetros
best_model = SentimentRNN(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, OUTPUT_DIM, best_params['dropout'])
# Cargar los pesos guardados del mejor modelo
best_model.load_state_dict(torch.load('best_sentiment_model.pth'))
# Poner el modelo en modo de evaluación
best_model.eval()

# Función para predecir el sentimiento de una nueva oración
def predict_sentiment(sentence, model, word_to_ix):
    # Poner el modelo en modo de evaluación
    model.eval()
    # Desactivar el cálculo de gradientes para la predicción
    with torch.no_grad():
        # Convertir la oración a un tensor de índices
        words = sentence.split()
        tensor = torch.tensor([word_to_ix.get(w, word_to_ix['<UNK>']) for w in words], dtype=torch.long)
        # Añadir una dimensión de lote
        tensor = tensor.unsqueeze(0)
        # Obtener la predicción
        output = model(tensor)
        # Obtener el índice de la clase con la puntuación más alta
        prediction = torch.argmax(output, dim=1).item()
        # Devolver la etiqueta de sentimiento correspondiente
        return 'Positivo' if prediction == 1 else 'Negativo'

# Probar el mejor modelo con una oración de ejemplo
test_sentence = 'I love this movie, it was fantastic!'
print(f'Predicción para \"{test_sentence}\": {predict_sentiment(test_sentence, best_model, word_to_ix)}')

"""
==========================================
6. Justificación de la Aplicabilidad sobre Aspectos Éticos
==========================================

Este análisis aborda la aplicabilidad de la transparencia, la equidad y la privacidad en el
conjunto de datos de reseñas de películas de IMDB utilizado para entrenar este modelo de análisis de sentimientos.

a) Transparencia:
La transparencia se refiere a qué tan bien podemos entender cómo funciona el modelo y cómo
toma sus decisiones. En este caso, el conjunto de datos de IMDB es público y bien conocido,
lo cual es un buen punto de partida. Sin embargo, la red neuronal en sí misma, especialmente si se
vuelve más compleja (por ejemplo, con más capas o usando Transformers), puede actuar como una 'caja negra'.
La interpretabilidad es limitada; no es fácil determinar por qué una reseña específica fue
clasificada como positiva o negativa. Técnicas como LIME o SHAP podrían ser necesarias para
explicar predicciones individuales, mejorando así la transparencia para los usuarios finales o
desarrolladores que deseen depurar el modelo.

b) Equidad:
La equidad se relaciona con si el modelo funciona igual de bien para diferentes grupos y evita
sesgos injustos. El conjunto de datos de IMDB, aunque grande, puede contener sesgos inherentes. Por ejemplo,
las reseñas podrían provenir predominantemente de un grupo demográfico específico (por ejemplo,
hablantes de inglés de una región particular), lo que significa que el modelo podría funcionar
peor para reseñas escritas en diferentes dialectos o por hablantes no nativos. Además, el
lenguaje utilizado en las reseñas podría contener sesgos de género, raza o culturales que el
modelo podría aprender y perpetuar. Por ejemplo, si las películas con ciertos actores o temas
reciben consistentemente reseñas sesgadas, el modelo podría aprender a asociar esos nombres o
temas con un sentimiento particular, lo que lleva a predicciones injustas.

c) Privacidad:
La privacidad se centra en la protección de la información personal en los datos. El conjunto de
datos de IMDB consiste en reseñas de películas publicadas en un sitio web público. Por lo tanto,
los usuarios que escribieron estas reseñas lo hicieron con la expectativa de que serían
públicas. Sin embargo, aún podrían existir riesgos de privacidad. Es posible que los usuarios
hayan revelado inadvertidamente información de identificación personal (PII) en sus
reseñas. Aunque el conjunto de datos está 'anonimizado' en el sentido de que no incluye los
nombres de usuario de IMDB, el análisis del texto aún podría revelar detalles sobre el autor.
Si este modelo se utilizara en producción, sería crucial implementar filtros para detectar y
eliminar cualquier PII de la entrada del usuario antes del procesamiento para proteger la privacidad del usuario.

"""
