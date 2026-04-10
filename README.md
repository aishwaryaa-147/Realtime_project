# Fake Images and Videos Detection System

An AI-based system using CNN-LSTM architecture to detect manipulated and deepfake images and videos. This system combines spatial feature extraction through CNN and temporal sequence learning through LSTM for robust deepfake detection.

## Features

- **Dual Detection**: Supports both image and video deepfake detection
- **CNN-LSTM Architecture**: Combines spatial and temporal feature extraction
- **Face Detection**: Automatic face detection and cropping for focused analysis
- **Data Augmentation**: Comprehensive augmentation pipeline for improved generalization
- **Real-time Detection**: Webcam-based real-time deepfake detection
- **Hyperparameter Tuning**: Built-in support for model optimization
- **Comprehensive Evaluation**: Detailed metrics including confusion matrix, ROC curves, and classification reports
- **Visualization**: Training history plots and result visualizations

## Technologies Used

- **Deep Learning**: TensorFlow, Keras
- **Computer Vision**: OpenCV
- **Data Processing**: NumPy, Pandas
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn
- **Data Augmentation**: Albumentations

## Project Structure

```
Fake Image and Video Detection system/
    src/
        __init__.py
        data_preprocessing.py    # Data loading and preprocessing
        models.py               # CNN and CNN-LSTM model architectures
        training.py             # Training pipelines and utilities
        inference.py            # Inference and detection classes
        utils.py                # Utility functions and visualizers
    main.py                    # Main CLI interface
    requirements.txt           # Python dependencies
    README.md                  # This file
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "Fake Image and Video Detectio system"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure you have the required datasets (FaceForensics++, DFDC, or custom datasets)

## Dataset Structure

Organize your dataset as follows:

### For Images:
```
data/
    fake/
        image1.jpg
        image2.jpg
        ...
    real/
        image1.jpg
        image2.jpg
        ...
```

### For Videos:
```
data/
    fake/
        video1.mp4
        video2.mp4
        ...
    real/
        video1.mp4
        video2.mp4
        ...
```

## Usage

### Training Models

#### Train Video Detection Model:
```bash
python main.py train-video --data-dir path/to/video/dataset --model-dir models
```

#### Train Image Detection Model:
```bash
python main.py train-image --data-dir path/to/image/dataset --model-dir models
```

### Detection

#### Detect Deepfakes in Single Video:
```bash
python main.py detect-video --model models/video_cnn_lstm.h5 --input path/to/video.mp4
```

#### Detect Deepfakes in Multiple Videos:
```bash
python main.py detect-video --model models/video_cnn_lstm.h5 --input-dir path/to/videos/ --output results.json
```

#### Detect Deepfakes in Single Image:
```bash
python main.py detect-image --model models/image_cnn.h5 --input path/to/image.jpg
```

#### Detect Deepfakes in Multiple Images:
```bash
python main.py detect-image --model models/image_cnn.h5 --input-dir path/to/images/ --output results.json
```

### Real-time Detection

#### Real-time Detection from Webcam:
```bash
python main.py realtime --model models/image_cnn.h5 --type image
```

### Model Evaluation

#### Evaluate Model Performance:
```bash
python main.py evaluate --model models/video_cnn_lstm.h5 --test-data-dir path/to/test/data --type video
```

### Dataset Analysis

#### Analyze Dataset Characteristics:
```bash
python main.py analyze --data-dir path/to/dataset --type video --plot
```

## Model Architecture

### CNN-LSTM for Videos
- **CNN Backbone**: EfficientNetB0 for spatial feature extraction
- **LSTM Layers**: Temporal sequence learning across video frames
- **TimeDistributed Wrapper**: Applies CNN to each frame independently
- **Dense Layers**: Final classification layers with dropout

### CNN for Images
- **CNN Backbone**: EfficientNetB0 pre-trained on ImageNet
- **Custom Layers**: Additional dense layers for fine-tuning
- **Dropout**: Regularization to prevent overfitting

## Configuration

Create a configuration file (JSON) to customize parameters:

```json
{
    "video": {
        "frame_size": [224, 224],
        "max_frames": 30,
        "fps": 30,
        "batch_size": 16,
        "epochs": 50,
        "fine_tune_epochs": 20,
        "lstm_units": 256,
        "dropout_rate": 0.5
    },
    "image": {
        "image_size": [224, 224],
        "batch_size": 32,
        "epochs": 50,
        "fine_tune_epochs": 20,
        "dropout_rate": 0.5
    },
    "training": {
        "test_size": 0.2,
        "val_size": 0.2,
        "early_stopping_patience": 10,
        "lr_reduction_patience": 5
    },
    "inference": {
        "threshold": 0.5
    }
}
```

Use the configuration file:
```bash
python main.py train-video --data-dir data/videos --config config.json
```

## Data Preprocessing

### Video Processing
- **Frame Extraction**: Uniform sampling across video duration
- **Face Detection**: Haar cascade for face detection
- **Resizing**: Standardized frame dimensions (224x224)
- **Normalization**: ImageNet mean and std normalization
- **Augmentation**: Horizontal flip, rotation, brightness, blur

### Image Processing
- **Face Detection**: Automatic face detection and cropping
- **Center Crop**: Fallback when no face is detected
- **Resizing**: Standardized image dimensions (224x224)
- **Normalization**: ImageNet mean and std normalization
- **Augmentation**: Same pipeline as videos

## Training Pipeline

1. **Data Loading**: Load and split dataset into train/val/test
2. **Preprocessing**: Apply face detection, resizing, normalization
3. **Model Building**: Construct CNN-LSTM or CNN architecture
4. **Initial Training**: Train with frozen backbone layers
5. **Fine-tuning**: Unfreeze and train with lower learning rate
6. **Evaluation**: Comprehensive metrics and visualizations

## Evaluation Metrics

- **Accuracy**: Overall classification accuracy
- **Precision**: Positive predictive value
- **Recall**: Sensitivity or true positive rate
- **F1-Score**: Harmonic mean of precision and recall
- **ROC AUC**: Area under the ROC curve
- **Confusion Matrix**: Detailed classification results

## Performance Optimization

### Hyperparameter Tuning
- Learning rate scheduling
- Batch size optimization
- Dropout rate adjustment
- LSTM units configuration
- Data augmentation intensity

### Model Optimization
- Transfer learning from ImageNet
- Progressive unfreezing
- Early stopping
- Learning rate reduction

## Real-world Applications

- **Social Media**: Detect manipulated content
- **News Verification**: Verify authenticity of visual content
- **Security**: Identity verification and fraud detection
- **Content Moderation**: Automated content filtering
- **Forensics**: Digital evidence analysis

## Limitations

- Requires high-quality face detection
- Performance depends on training data quality
- May struggle with novel deepfake techniques
- Computational requirements for video processing

## Future Enhancements

- **Multi-modal Detection**: Audio-visual deepfake detection
- **Advanced Architectures**: Vision Transformers, Graph Neural Networks
- **Explainability**: Attention mechanisms and saliency maps
- **Edge Deployment**: Mobile and embedded device optimization
- **Continuous Learning**: Online learning capabilities

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- FaceForensics++ dataset
- DeepFake Detection Challenge (DFDC) dataset
- TensorFlow and Keras communities
- OpenCV team
- Albumentations library

## Contact

For questions, suggestions, or issues, please open an issue on the GitHub repository.

---

**Note**: This system is designed for research and educational purposes. Always verify results with multiple detection methods in real-world applications.
