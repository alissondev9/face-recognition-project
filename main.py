readme = """
# Sistema de Detecção e Reconhecimento Facial

Projeto de visão computacional desenvolvido em Python utilizando TensorFlow, Keras e OpenCV.  
O sistema é capaz de detectar múltiplos rostos em tempo real através da webcam e classificá-los utilizando uma rede neural convolucional treinada com um conjunto de imagens.

## Funcionalidades

- Detecção de faces em tempo real
- Reconhecimento de múltiplas faces
- Classificação utilizando CNN
- Treinamento com dataset personalizado
- Integração com webcam usando OpenCV

## Tecnologias Utilizadas

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Scikit-learn

## Estrutura do Projeto

face-recognition-project/

dataset/
    pessoa1/
    pessoa2/

models/
    face_classifier.h5

utils/
    face_detector.py
    preprocess.py

train_classifier.py
recognize_faces.py
requirements.txt
README.md

## Instalação

Instale as dependências do projeto:

pip install -r requirements.txt

## Treinamento do Modelo

Execute o script de treinamento:

python train_classifier.py

O modelo treinado será salvo na pasta **models**.

## Execução do Reconhecimento Facial

Para iniciar o reconhecimento facial em tempo real:

python recognize_faces.py

A webcam será aberta e o sistema irá detectar e reconhecer faces automaticamente.

## Dataset

As imagens devem ser organizadas da seguinte forma:

dataset/
    pessoa1/
        img1.jpg
        img2.jpg
    pessoa2/
        img1.jpg
        img2.jpg

Recomendado utilizar entre **50 e 100 imagens por pessoa**.

## Licença

Projeto desenvolvido para fins educacionais.
"""

with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme)

print("README.md criado com sucesso!")