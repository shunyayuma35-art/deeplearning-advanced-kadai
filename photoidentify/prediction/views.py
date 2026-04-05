from django.shortcuts import render
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions
import numpy as np
import os

model = load_model(os.path.join(os.path.dirname(__file__), 'vgg16.h5'))

def index(request):
    results = None
    if request.method == 'POST' and request.FILES.get('image'):
        img_file = request.FILES['image']
        img = image.load_img(img_file.file, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        preds = model.predict(x)
        results = decode_predictions(preds, top=5)[0]
    return render(request, 'prediction/index.html', {
        'results': results,
    })