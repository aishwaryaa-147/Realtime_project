#!/usr/bin/env python3
"""
Fake Images and Videos Detection System
CNN-LSTM based deepfake detection for images and videos
"""

import os
import sys
import argparse
import json
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.training import VideoTrainer, ImageTrainer
from src.inference import VideoDetector, ImageDetector, RealTimeDetector, ModelEvaluator
from src.utils import ConfigManager, DatasetAnalyzer, Visualizer, Logger


def train_video_model(args):
    """Train video deepfake detection model"""
    print("=== Training Video Deepfake Detection Model ===")
    
    # Load configuration
    if args.config:
        config = ConfigManager.load_config(args.config)
    else:
        config = ConfigManager.get_default_config()
    
    # Create trainer
    trainer = VideoTrainer(args.data_dir, args.model_dir)
    
    # Train model
    results = trainer.train_model(
        epochs=config['video']['epochs'],
        batch_size=config['video']['batch_size'],
        fine_tune_epochs=config['video']['fine_tune_epochs']
    )
    
    # Save results
    results_path = os.path.join(args.model_dir, 'video_results.json')
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if key == 'model':
                continue  # Skip model object
            elif key == 'confusion_matrix':
                serializable_results[key] = value.tolist()
            elif hasattr(value, 'history'):
                # Convert history dict
                serializable_results[key] = {k: v for k, v in value.history.items()}
            else:
                serializable_results[key] = value
        
        json.dump(serializable_results, f, indent=4)
    
    # Log experiment
    Logger.log_experiment(config, serializable_results, 
                        os.path.join(args.model_dir, 'experiments.json'))
    
    print(f"Training completed! Results saved to {results_path}")
    print(f"Model saved to {os.path.join(args.model_dir, 'video_cnn_lstm.h5')}")


def train_image_model(args):
    """Train image deepfake detection model"""
    print("=== Training Image Deepfake Detection Model ===")
    
    # Load configuration
    if args.config:
        config = ConfigManager.load_config(args.config)
    else:
        config = ConfigManager.get_default_config()
    
    # Create trainer
    trainer = ImageTrainer(args.data_dir, args.model_dir)
    
    # Train model
    results = trainer.train_model(
        epochs=config['image']['epochs'],
        batch_size=config['image']['batch_size'],
        fine_tune_epochs=config['image']['fine_tune_epochs']
    )
    
    # Save results
    results_path = os.path.join(args.model_dir, 'image_results.json')
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if key == 'model':
                continue  # Skip model object
            elif key == 'confusion_matrix':
                serializable_results[key] = value.tolist()
            elif hasattr(value, 'history'):
                # Convert history dict
                serializable_results[key] = {k: v for k, v in value.history.items()}
            else:
                serializable_results[key] = value
        
        json.dump(serializable_results, f, indent=4)
    
    # Log experiment
    Logger.log_experiment(config, serializable_results, 
                        os.path.join(args.model_dir, 'experiments.json'))
    
    print(f"Training completed! Results saved to {results_path}")
    print(f"Model saved to {os.path.join(args.model_dir, 'image_cnn.h5')}")


def detect_video(args):
    """Detect deepfakes in video"""
    print("=== Video Deepfake Detection ===")
    
    # Load configuration
    if args.config:
        config = ConfigManager.load_config(args.config)
    else:
        config = ConfigManager.get_default_config()
    
    # Create detector
    detector = VideoDetector(args.model, config['inference']['threshold'])
    
    if args.input_dir:
        # Process all videos in directory
        import glob
        video_paths = glob.glob(os.path.join(args.input_dir, "*.mp4")) + \
                     glob.glob(os.path.join(args.input_dir, "*.avi")) + \
                     glob.glob(os.path.join(args.input_dir, "*.mov"))
        
        results = detector.batch_predict(video_paths)
        
        # Save results
        results_path = args.output or "video_detection_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"Processed {len(video_paths)} videos")
        print(f"Results saved to {results_path}")
        
        # Print summary
        fake_count = sum(1 for r in results if r.get('predicted_class') == 'fake')
        real_count = sum(1 for r in results if r.get('predicted_class') == 'real')
        print(f"Fake videos: {fake_count}")
        print(f"Real videos: {real_count}")
        
    else:
        # Process single video
        result = detector.predict_video(args.input)
        
        print(f"Video: {args.input}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Fake Probability: {result['fake_probability']:.4f}")
        print(f"Real Probability: {result['real_probability']:.4f}")
        
        if args.detailed:
            detailed_result = detector.analyze_video_frames(args.input)
            print(f"\nDetailed Analysis:")
            print(f"Total frames: {detailed_result['total_frames']}")
            print(f"Fake frames: {detailed_result['fake_frames']} ({detailed_result['fake_percentage']:.1f}%)")
            print(f"Real frames: {detailed_result['real_frames']} ({detailed_result['real_percentage']:.1f}%)")


def detect_image(args):
    """Detect deepfakes in image"""
    print("=== Image Deepfake Detection ===")
    
    # Load configuration
    if args.config:
        config = ConfigManager.load_config(args.config)
    else:
        config = ConfigManager.get_default_config()
    
    # Create detector
    detector = ImageDetector(args.model, config['inference']['threshold'])
    
    if args.input_dir:
        # Process all images in directory
        import glob
        image_paths = glob.glob(os.path.join(args.input_dir, "*.jpg")) + \
                     glob.glob(os.path.join(args.input_dir, "*.jpeg")) + \
                     glob.glob(os.path.join(args.input_dir, "*.png")) + \
                     glob.glob(os.path.join(args.input_dir, "*.bmp"))
        
        results = detector.batch_predict(image_paths)
        
        # Save results
        results_path = args.output or "image_detection_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"Processed {len(image_paths)} images")
        print(f"Results saved to {results_path}")
        
        # Print summary
        fake_count = sum(1 for r in results if r.get('predicted_class') == 'fake')
        real_count = sum(1 for r in results if r.get('predicted_class') == 'real')
        print(f"Fake images: {fake_count}")
        print(f"Real images: {real_count}")
        
    else:
        # Process single image
        result = detector.predict_image(args.input)
        
        print(f"Image: {args.input}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Fake Probability: {result['fake_probability']:.4f}")
        print(f"Real Probability: {result['real_probability']:.4f}")


def real_time_detection(args):
    """Real-time deepfake detection from webcam"""
    print("=== Real-time Deepfake Detection ===")
    
    # Load configuration
    if args.config:
        config = ConfigManager.load_config(args.config)
    else:
        config = ConfigManager.get_default_config()
    
    # Create detector
    detector = RealTimeDetector(args.model, args.type, config['inference']['threshold'])
    
    print("Starting real-time detection...")
    print("Press 'q' to quit")
    print("Press 's' to save current frame for analysis")
    
    detector.detect_from_webcam()


def evaluate_model(args):
    """Evaluate model performance"""
    print("=== Model Evaluation ===")
    
    # Create evaluator
    evaluator = ModelEvaluator(args.model, args.type)
    
    # Evaluate on test dataset
    results = evaluator.evaluate_dataset(args.test_data_dir)
    
    # Save results
    results_path = args.output or "model_evaluation_results.json"
    
    # Convert numpy arrays to lists for JSON serialization
    serializable_results = results.copy()
    serializable_results['confusion_matrix'] = results['confusion_matrix'].tolist()
    
    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    
    print(f"Evaluation completed!")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"ROC AUC: {results['roc_auc']:.4f}")
    print(f"Total samples: {results['total_samples']}")
    print(f"Results saved to {results_path}")
    
    # Print classification report
    print("\nClassification Report:")
    print(results['classification_report'])


def analyze_dataset(args):
    """Analyze dataset characteristics"""
    print("=== Dataset Analysis ===")
    
    # Analyze dataset
    analyzer = DatasetAnalyzer()
    stats = analyzer.analyze_dataset(args.data_dir, args.type)
    
    # Save results
    results_path = args.output or "dataset_analysis.json"
    with open(results_path, 'w') as f:
        json.dump(stats, f, indent=4)
    
    print(f"Dataset analysis completed!")
    print(f"Total samples: {stats['total_samples']}")
    print(f"Fake samples: {stats['fake_samples']} ({stats['fake_percentage']:.1f}%)")
    print(f"Real samples: {stats['real_samples']} ({stats['real_percentage']:.1f}%)")
    print(f"Average file size: {stats['avg_file_size_mb']:.2f} MB")
    print(f"Results saved to {results_path}")
    
    # Plot distribution
    if args.plot:
        plot_path = results_path.replace('.json', '.png')
        analyzer.plot_dataset_distribution(stats, plot_path)
        print(f"Distribution plot saved to {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Fake Images and Videos Detection System")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Training commands
    train_video_parser = subparsers.add_parser('train-video', help='Train video detection model')
    train_video_parser.add_argument('--data-dir', required=True, help='Training data directory')
    train_video_parser.add_argument('--model-dir', default='models', help='Model save directory')
    train_video_parser.add_argument('--config', help='Configuration file path')
    
    train_image_parser = subparsers.add_parser('train-image', help='Train image detection model')
    train_image_parser.add_argument('--data-dir', required=True, help='Training data directory')
    train_image_parser.add_argument('--model-dir', default='models', help='Model save directory')
    train_image_parser.add_argument('--config', help='Configuration file path')
    
    # Detection commands
    detect_video_parser = subparsers.add_parser('detect-video', help='Detect deepfakes in video')
    detect_video_parser.add_argument('--model', required=True, help='Trained model path')
    detect_video_parser.add_argument('--input', help='Single video file path')
    detect_video_parser.add_argument('--input-dir', help='Directory containing videos')
    detect_video_parser.add_argument('--output', help='Output results file')
    detect_video_parser.add_argument('--detailed', action='store_true', help='Show detailed frame analysis')
    detect_video_parser.add_argument('--config', help='Configuration file path')
    
    detect_image_parser = subparsers.add_parser('detect-image', help='Detect deepfakes in image')
    detect_image_parser.add_argument('--model', required=True, help='Trained model path')
    detect_image_parser.add_argument('--input', help='Single image file path')
    detect_image_parser.add_argument('--input-dir', help='Directory containing images')
    detect_image_parser.add_argument('--output', help='Output results file')
    detect_image_parser.add_argument('--config', help='Configuration file path')
    
    # Real-time detection
    realtime_parser = subparsers.add_parser('realtime', help='Real-time detection from webcam')
    realtime_parser.add_argument('--model', required=True, help='Trained model path')
    realtime_parser.add_argument('--type', choices=['image', 'video'], default='image', help='Detector type')
    realtime_parser.add_argument('--config', help='Configuration file path')
    
    # Evaluation command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model performance')
    eval_parser.add_argument('--model', required=True, help='Trained model path')
    eval_parser.add_argument('--test-data-dir', required=True, help='Test data directory')
    eval_parser.add_argument('--type', choices=['image', 'video'], required=True, help='Model type')
    eval_parser.add_argument('--output', help='Output results file')
    
    # Dataset analysis command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze dataset')
    analyze_parser.add_argument('--data-dir', required=True, help='Dataset directory')
    analyze_parser.add_argument('--type', choices=['image', 'video'], required=True, help='Dataset type')
    analyze_parser.add_argument('--output', help='Output results file')
    analyze_parser.add_argument('--plot', action='store_true', help='Generate distribution plots')
    
    args = parser.parse_args()
    
    if args.command == 'train-video':
        train_video_model(args)
    elif args.command == 'train-image':
        train_image_model(args)
    elif args.command == 'detect-video':
        detect_video(args)
    elif args.command == 'detect-image':
        detect_image(args)
    elif args.command == 'realtime':
        real_time_detection(args)
    elif args.command == 'evaluate':
        evaluate_model(args)
    elif args.command == 'analyze':
        analyze_dataset(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
