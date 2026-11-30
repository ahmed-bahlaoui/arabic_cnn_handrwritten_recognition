## Arabic handwritten character recognition using CNN 

#### special thanks to the people who made curated this dataset, for without them, it would have not been possible to work on this project

> El-Sawy, A., EL-Bakry, H., Loey, M. (2017). CNN for Handwritten Arabic Digits Recognition Based on LeNet-5. In: Hassanien, A., Shaalan, K., Gaber, T., Azar, A., Tolba, M. (eds) Proceedings of the International Conference on Advanced Intelligent Systems and Informatics 2016. AISI 2016. Advances in Intelligent Systems and Computing, vol 533. Springer, Cham. https://doi.org/10.1007/978-3-319-48308-5_54


# Objectives:
this is a UI wrapper based on the project I did on kaggle to train a CNN with the purpose of **recognizing arabic handwritten characters**
![gradio application screenshot](images/overview.png)
Here is the code for training the **CNN architecture on kaggle**
**Here is the link:** [Kaggle notebook](https://www.kaggle.com/code/ahmedbahlaoui/arabic-handwritten-character-recognition-using-cnn)

## Run the application with uv

The project requires Python 3.14 or newer and uses uv to manage its dependencies. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first, then run these commands from the project root:

```powershell
uv python install 3.14
uv sync
uv run python app.py
```

`uv sync` creates the project environment and installs the dependencies from `uv.lock`. The command starts the Gradio app; open the local URL printed in the terminal, draw an Arabic character, and view the top predictions. The app also enables Gradio's share link, which makes the app accessible through a public URL while it is running.

# Dataset
The dataset is composed of **16,800 images**.The forms were scanned at the resolution of **300 dpi**

Each block is segmented automatically using Matlab 2016a to determining the coordinates for each block. The database is partitioned into two sets:

- **a training set containing 13440 images (480 images per class)**
- **a test set containing 3360 images (120 images per class)**
- The dataset is split in the **ratio 4:1** which means we have **80% of all pictures used for training and 20% for testing/validation**

Here is what our dataset looks like
![](images/dataset.png)
This dataset was sourced from **kaggle from the following link:**[https://www.kaggle.com/datasets/mloey1/ahcd1/data](https://www.kaggle.com/datasets/mloey1/ahcd1/data)







## Model architecture
the model I chose for this classification task is a 3 block CNN with the following features:
This **CNN model** will contain the following:

---
### Input layer
**Image of dimensions: 1 × 32 × 32**

---

### Block 1:
-  **Conv2D: 32 filters, 3 × 3, padding=1**
-  **BatchNorm → ReLU → MaxPool 2 × 2**

#### Output: $16 \times 16 \times 32$
---


### Block 2
+ **Conv2D: 64 filters, 3 × 3, padding=1**
+ **BatchNorm → ReLU → MaxPool 2 × 2**
#### Output: $8 \times 8 \times 64$

---
 
### Block 3
+ **Conv2D: 128 filters, 3 × 3, padding=1**
+ **BatchNorm → ReLU → MaxPool 2 × 2**

#### Output: $4 \times 4 \times 128$
---

### Global average pooling 128 features
---
### Dropout(0.3)
---

### Linear (128 to Softmax 28) + logits 28 classes


### Here is a visual representation of the model in the flow view
![model architecture](images/arabic_cnn_flow.png)

