"""
Enhanced Training Script for Context-Dependent Learning Models
Includes: Stronger regularization, L2 loss, better early stopping
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

from models import BaselineModel, ContextConditionalModel, MixtureOfExpertsModel


class ContextLearningTrainer:
    """
    Enhanced trainer with stronger regularization.
    """
    
    def __init__(self, model, model_name, device='cpu', l2_lambda=0.01):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model to train
            model_name: Name for saving/logging
            device: 'cpu' or 'cuda'
            l2_lambda: L2 regularization weight (NEW)
        """
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.l2_lambda = l2_lambda
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_acc_context': {},
            'l2_reg': [],  # NEW: Track regularization
        }
        
    def train_epoch(self, train_loader, optimizer, criterion):
        """
        Train for one epoch with L2 regularization.
        """
        self.model.train()
        total_loss = 0
        total_ce_loss = 0
        total_l2_loss = 0
        correct = 0
        total = 0
        
        context_to_num_classes = {
            0: 5,  # color
            1: 5,  # shape
            2: 3,  # size
            3: 9   # location
        }
        
        for batch_idx, (shape, color, size, loc_h, loc_v, context, labels) in enumerate(train_loader):
            shape = shape.to(self.device)
            color = color.to(self.device)
            size = size.to(self.device)
            loc_h = loc_h.to(self.device)
            loc_v = loc_v.to(self.device)
            context = context.to(self.device)
            labels = labels.to(self.device).long()
            
            # Forward pass
            optimizer.zero_grad()
            num_classes = context_to_num_classes[int(context[0])]
            
            if isinstance(self.model, BaselineModel):
                outputs = self.model(shape, color, size, loc_h, loc_v, num_classes=num_classes)
            else:
                outputs = self.model(shape, color, size, loc_h, loc_v, context, num_classes=num_classes)
            
            # Compute loss with L2 regularization
            ce_loss = criterion(outputs, labels)
            
            # L2 regularization
            l2_reg = torch.tensor(0., device=self.device)
            for param in self.model.parameters():
                l2_reg += torch.norm(param, p=2)
            
            loss = ce_loss + self.l2_lambda * l2_reg
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping (NEW)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            total_ce_loss += ce_loss.item()
            total_l2_loss += l2_reg.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        avg_ce_loss = total_ce_loss / len(train_loader)
        avg_l2_loss = total_l2_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, avg_ce_loss, avg_l2_loss, accuracy
    
    def evaluate(self, data_loader, criterion):
        """
        Evaluate model on validation/test data.
        
        Returns:
            avg_loss, overall_acc, context_acc_dict
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        # Track per-context accuracy
        context_correct = {}
        context_total = {}
        
        with torch.no_grad():
            for shape, color, size, loc_h, loc_v, context, labels in data_loader:
                shape = shape.to(self.device)
                color = color.to(self.device)
                size = size.to(self.device)
                loc_h = loc_h.to(self.device)
                loc_v = loc_v.to(self.device)
                context = context.to(self.device)
                labels = labels.to(self.device).long()
                
                if isinstance(self.model, BaselineModel):
                    outputs = self.model(shape, color, size, loc_h, loc_v)
                else:
                    outputs = self.model(shape, color, size, loc_h, loc_v, context)
                
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Per-context accuracy
                unique_contexts = context.unique()
                for ctx in unique_contexts:
                    mask = (context == ctx)
                    ctx = int(ctx.item())
                    if ctx not in context_correct:
                        context_correct[ctx] = 0
                        context_total[ctx] = 0
                    context_correct[ctx] += predicted[mask].eq(labels[mask]).sum().item()
                    context_total[ctx] += mask.sum().item()
        
        avg_loss = total_loss / len(data_loader)
        overall_acc = 100. * correct / total
        context_acc = {ctx: 100. * context_correct[ctx] / context_total[ctx]
                       for ctx in context_correct}
        
        return avg_loss, overall_acc, context_acc
    
    def train(self, train_loader, val_loader, epochs=100, lr=0.0001, 
              save_dir='checkpoints', patience=15):
        """
        Full training loop with validation.
        
        IMPROVEMENTS:
        - Lower learning rate (0.0001 vs 0.001)
        - More epochs (100 vs 50)
        - Increased patience (15 vs 10)
        - Learning rate scheduling
        """
        os.makedirs(save_dir, exist_ok=True)
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=0.0001)
        
        # Learning rate scheduler (NEW)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        
        criterion = nn.CrossEntropyLoss()
        
        best_val_acc = 0
        patience_counter = 0
        
        print("\n" + "="*70)
        print(f"TRAINING {self.model_name.upper()}")
        print("="*70)
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {lr}")
        print(f"L2 lambda: {self.l2_lambda}")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Patience: {patience}")
        print("="*70 + "\n")
        
        for epoch in range(epochs):
            # Train
            train_loss, train_ce_loss, train_l2_loss, train_acc = self.train_epoch(
                train_loader, optimizer, criterion
            )
            
            # Validate
            val_loss, val_acc, val_acc_ctx = self.evaluate(val_loader, criterion)
            
            # Update learning rate
            scheduler.step(val_acc)
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['l2_reg'].append(train_l2_loss)
            
            for ctx, acc in val_acc_ctx.items():
                if ctx not in self.history['val_acc_context']:
                    self.history['val_acc_context'][ctx] = []
                self.history['val_acc_context'][ctx].append(acc)
            
            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                ctx_acc_str = " | ".join([f"Ctx{ctx}: {acc:.1f}%" 
                                          for ctx, acc in val_acc_ctx.items()])
                
                print(f"Epoch [{epoch+1:3d}/{epochs}] | "
                      f"Train Loss: {train_loss:.4f} (CE: {train_ce_loss:.4f}, L2: {train_l2_loss:.4f}) | "
                      f"Train Acc: {train_acc:.2f}% | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                      f"{ctx_acc_str}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.save_checkpoint(save_dir, epoch, is_best=True)
                print(f" Val Acc: {val_acc:.2f}%")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n Early stopping at epoch {epoch+1} (patience={patience})")
                break
        
        print("\n" + "="*70)
        print(f"TRAINING COMPLETE - Best Val Acc: {best_val_acc:.2f}%")
        print("="*70 + "\n")
        
        return self.history
    
    def save_checkpoint(self, save_dir, epoch, is_best=False):
        """
        Save model checkpoint.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'history': self.history,
            'l2_lambda': self.l2_lambda
        }
        
        if is_best:
            path = os.path.join(save_dir, f'{self.model_name}_best.pth')
            torch.save(checkpoint, path)
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model checkpoint.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint['history']
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def plot_training_curves(self, save_path=None):
        """
        Plot training and validation curves.
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Plot 1: Loss curves
        axes[0, 0].plot(epochs, self.history['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(epochs, self.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title(f'{self.model_name} - Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Plot 2: Accuracy curves
        axes[0, 1].plot(epochs, self.history['train_acc'], label='Train Acc', linewidth=2)
        axes[0, 1].plot(epochs, self.history['val_acc'], label='Val Acc', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title(f'{self.model_name} - Overall Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].set_ylim([0, 105])
        
        # Plot 3: Generalization gap (NEW)
        gap = [t - v for t, v in zip(self.history['train_acc'], self.history['val_acc'])]
        axes[0, 2].plot(epochs, gap, linewidth=2, color='red')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Accuracy Gap (%)')
        axes[0, 2].set_title(f'{self.model_name} - Generalization Gap')
        axes[0, 2].grid(alpha=0.3)
        axes[0, 2].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[0, 2].axhline(y=10, color='orange', linestyle='--', alpha=0.5, label='10% gap')
        axes[0, 2].legend()
        
        # Plot 4: Per-context accuracy
        for ctx, acc_list in self.history['val_acc_context'].items():
            ctx_names = {0: 'Color', 1: 'Shape', 2: 'Size', 3: 'Location'}
            label = f"Context {ctx} ({ctx_names.get(ctx, 'Unknown')})"
            axes[1, 0].plot(epochs, acc_list, label=label, linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy (%)')
        axes[1, 0].set_title(f'{self.model_name} - Per-Context Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        axes[1, 0].set_ylim([0, 105])
        
        # Plot 5: Context accuracy variance (NEW)
        if len(self.history['val_acc_context']) >= 2:
            ctx_variance = []
            for i in range(len(epochs)):
                accs = [self.history['val_acc_context'][ctx][i] 
                        for ctx in self.history['val_acc_context']]
                ctx_variance.append(np.std(accs))
            
            axes[1, 1].plot(epochs, ctx_variance, linewidth=2, color='purple')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Std Dev (%)')
            axes[1, 1].set_title(f'{self.model_name} - Context Performance Variance')
            axes[1, 1].grid(alpha=0.3)
            axes[1, 1].axhline(y=5, color='orange', linestyle='--', alpha=0.5, label='5% threshold')
            axes[1, 1].legend()
        
        # Plot 6: L2 regularization (NEW)
        if len(self.history['l2_reg']) > 0:
            axes[1, 2].plot(epochs, self.history['l2_reg'], linewidth=2, color='green')
            axes[1, 2].set_xlabel('Epoch')
            axes[1, 2].set_ylabel('L2 Norm')
            axes[1, 2].set_title(f'{self.model_name} - L2 Regularization')
            axes[1, 2].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curves saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def load_data(data_path='data/train_data.npz'):
    """
    Load dataset from .npz file.
    """
    data = np.load(data_path, allow_pickle=True)
    return data


def create_dataloaders(train_data, val_data, batch_size=64):
    """
    Create PyTorch DataLoaders from numpy arrays.
    
    IMPROVEMENT: Increased batch size from 32 to 64
    """
    # Convert to tensors
    train_shape = torch.FloatTensor(train_data['shape'])
    train_color = torch.FloatTensor(train_data['color'])
    train_size = torch.FloatTensor(train_data['size'])
    train_loc_h = torch.FloatTensor(train_data['location_h'])
    train_loc_v = torch.FloatTensor(train_data['location_v'])
    train_context = torch.FloatTensor(train_data['context'])
    train_labels = torch.LongTensor(train_data['label'])

    val_shape = torch.FloatTensor(val_data['shape'])
    val_color = torch.FloatTensor(val_data['color'])
    val_size = torch.FloatTensor(val_data['size'])
    val_loc_h = torch.FloatTensor(val_data['location_h'])
    val_loc_v = torch.FloatTensor(val_data['location_v'])
    val_context = torch.FloatTensor(val_data['context'])
    val_labels = torch.LongTensor(val_data['label'])
    
    # Create datasets
    train_dataset = TensorDataset(
        train_shape, train_color, train_size,
        train_loc_h, train_loc_v, train_context, train_labels
    )
    val_dataset = TensorDataset(
        val_shape, val_color, val_size,
        val_loc_h, val_loc_v, val_context, val_labels
    )

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def train_all_models(data_dir='data', save_dir='checkpoints', 
                     epochs=100, lr=0.0001, batch_size=64, l2_lambda=0.01):
    """
    Train all three models with enhanced regularization.
    
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}\n")
    
    # Load data
    print("Loading data...")
    train_data = load_data(os.path.join(data_dir, 'train_data.npz'))
    val_data = load_data(os.path.join(data_dir, 'val_data.npz'))
    
    # Print data stats
    if 'is_noisy' in train_data:
        noise_pct = 100 * train_data['is_noisy'].sum() / len(train_data['is_noisy'])
        print(f"Training data: {len(train_data['shape'])} samples ({noise_pct:.1f}% label noise)")
    else:
        print(f"Training data: {len(train_data['shape'])} samples")
    print(f"Validation data: {len(val_data['shape'])} samples\n")
    
    train_loader, val_loader = create_dataloaders(train_data, val_data, batch_size)
    
    # Initialize models
    models = {
        'baseline': BaselineModel(),
        'context_conditional': ContextConditionalModel(),
        'mixture_of_experts': MixtureOfExpertsModel()
    }
    
    results = {}
    
    # Train each model
    for model_name, model in models.items():
        print(f"\n{'='*70}")
        print(f"Starting training: {model_name}")
        print(f"{'='*70}\n")
        
        trainer = ContextLearningTrainer(model, model_name, device, l2_lambda=l2_lambda)
        history = trainer.train(
            train_loader, val_loader, 
            epochs=epochs, lr=lr, 
            save_dir=save_dir,
            patience=15
        )
        
        # Plot training curves
        plot_path = os.path.join(save_dir, f'{model_name}_training_curves.png')
        trainer.plot_training_curves(save_path=plot_path)
        
        results[model_name] = history
    
    # Save results summary
    summary = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'hyperparameters': {
            'epochs': epochs,
            'learning_rate': lr,
            'batch_size': batch_size,
            'l2_lambda': l2_lambda
        },
        'final_results': {}
    }
    
    for model_name, history in results.items():
        # Compute generalization gap
        final_train_acc = history['train_acc'][-1]
        final_val_acc = history['val_acc'][-1]
        gen_gap = final_train_acc - final_val_acc
        
        # Gather per-context final accuracies
        context_acc_summary = {}
        for ctx, acc_list in history['val_acc_context'].items():
            context_acc_summary[f'final_context{ctx}_acc'] = acc_list[-1]
        
        summary['final_results'][model_name] = {
            'final_train_acc': final_train_acc,
            'final_val_acc': final_val_acc,
            'best_val_acc': max(history['val_acc']),
            'generalization_gap': gen_gap,
            **context_acc_summary
        }
    
    summary_path = os.path.join(save_dir, 'training_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*70)
    print("ALL MODELS TRAINED SUCCESSFULLY!")
    print("="*70)
    print("\nFinal Results:")
    for model_name, metrics in summary['final_results'].items():
        print(f"\n{model_name}:")
        print(f"  Best Val Acc: {metrics['best_val_acc']:.2f}%")
        print(f"  Final Val Acc: {metrics['final_val_acc']:.2f}%")
        print(f"  Generalization Gap: {metrics['generalization_gap']:.2f}%")
        for key, val in metrics.items():
            if key.startswith('final_context'):
                print(f"  {key.replace('_', ' ').title()}: {val:.2f}%")
    
    print(f"\nResults saved to: {save_dir}/")
    print("="*70 + "\n")


if __name__ == "__main__":
    # Enhanced training configuration
    CONFIG = {
        'data_dir': 'data',
        'save_dir': 'checkpoints',
        'epochs': 100, 
        'lr': 0.0001,
        'batch_size': 64,
        'l2_lambda': 0.01 
    }
    
    print("="*70)
    print("ENHANCED TRAINING CONFIGURATION")
    print("="*70)
    print(json.dumps(CONFIG, indent=2))
    print("="*70 + "\n")
    
    # Train all models
    train_all_models(**CONFIG)