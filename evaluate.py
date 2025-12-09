"""
Evaluation Script for Context-Dependent Learning Models
Tests on: standard, switching, generalization, and adversarial conditions
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import os

from models import BaselineModel, ContextConditionalModel, MixtureOfExpertsModel
from train import load_data, ContextLearningTrainer

CONTEXT_MAP = {
    0: {'name': 'Color', 'rule_feature': 'color', 'num_classes': 5},
    1: {'name': 'Shape', 'rule_feature': 'shape', 'num_classes': 5},
    2: {'name': 'Size', 'rule_feature': 'size', 'num_classes': 3},
    3: {'name': 'Location', 'rule_feature': 'location', 'num_classes': 9}
}

def get_label_by_context(context_id, features):
    """Calculates the correct label based on a given context and features."""
    if context_id == 0:
        return features['color']
    elif context_id == 1:
        return features['shape']
    elif context_id == 2:
        return features['size']
    elif context_id == 3:
        return features['location_v'] * 3 + features['location_h']
    return -1


class ModelEvaluator:
    """
    Comprehensive evaluation of trained models.
    """
    
    def __init__(self, model, model_name, checkpoint_path, device='cpu'):
        """
        Initialize evaluator and load trained model.
        """
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        
        # Load trained weights
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Loaded {model_name} from {checkpoint_path}")

    def _forward_pass(self, data_subset):
        """Helper method for forward pass."""
        max_num_classes = 9 
        
        shape = torch.FloatTensor(data_subset['shape']).to(self.device)
        color = torch.FloatTensor(data_subset['color']).to(self.device)
        size = torch.FloatTensor(data_subset['size']).to(self.device)
        location_h = torch.FloatTensor(data_subset['location_h']).to(self.device)
        location_v = torch.FloatTensor(data_subset['location_v']).to(self.device)
        context = torch.FloatTensor(data_subset['context']).to(self.device)
        
        with torch.no_grad():
            if isinstance(self.model, BaselineModel):
                outputs = self.model(shape, color, size, location_h, location_v, num_classes=max_num_classes)
            else:
                outputs = self.model(shape, color, size, location_h, location_v, context, num_classes=max_num_classes)
            
            _, predicted = outputs.max(1)
            predicted = predicted.cpu().numpy()
            
        return predicted, context.cpu().numpy()
    
    def evaluate_standard(self, test_data):
        """
        Evaluate on standard test set.
        """
        predicted, context_data = self._forward_pass(test_data)
        labels = test_data['label'].astype(int)
        
        # Overall accuracy
        overall_acc = 100. * np.mean(predicted == labels)
        
        # Per-context accuracy
        context_accs = {}
        for ctx_id in CONTEXT_MAP:
            mask = test_data['context'] == ctx_id
            if mask.sum() > 0:
                acc = 100. * np.mean(predicted[mask] == labels[mask])
                context_accs[ctx_id] = acc
            else:
                context_accs[ctx_id] = 0.0
        
        # Cross-context confusion
        confusion_errors = 0
        total_errors = 0
        
        for i in range(len(predicted)):
            if predicted[i] != labels[i]:
                total_errors += 1
                ctx_id = int(test_data['context'][i])
                pred = int(predicted[i])
                
                features = {
                    'shape': int(test_data['shape'][i]),
                    'color': int(test_data['color'][i]),
                    'size': int(test_data['size'][i]),
                    'location_h': int(test_data['location_h'][i]),
                    'location_v': int(test_data['location_v'][i])
                }
                
                # Check if error is due to applying another rule
                is_confused = False
                for other_ctx_id in CONTEXT_MAP:
                    if other_ctx_id != ctx_id:
                        other_rule_label = get_label_by_context(other_ctx_id, features)
                        if pred == other_rule_label:
                            is_confused = True
                            break
                
                if is_confused:
                    confusion_errors += 1

        confusion_rate = (confusion_errors / total_errors * 100) if total_errors > 0 else 0
        
        results = {
            'overall_acc': overall_acc,
            'context_accs': context_accs,
            'confusion_rate': confusion_rate,
            'predictions': predicted,
            'labels': labels
        }
        
        return results
    
    def evaluate_switching(self, switch_data):
        """
        Evaluate on switching task.
        """
        predicted, _ = self._forward_pass(switch_data)
        labels = switch_data['label'].astype(int)
        is_switch = switch_data['is_switch'].astype(int)
        
        # Accuracy on switch vs. repeat trials
        switch_mask = is_switch == 1
        repeat_mask = is_switch == 0
        
        switch_acc = 100. * np.mean(predicted[switch_mask] == labels[switch_mask]) if switch_mask.sum() > 0 else 0
        repeat_acc = 100. * np.mean(predicted[repeat_mask] == labels[repeat_mask]) if repeat_mask.sum() > 0 else 0
        
        switching_cost = repeat_acc - switch_acc
        
        # Check for surprise switches if available
        surprise_acc = None
        expected_acc = None
        if 'switch_type' in switch_data:
            surprise_mask = switch_data['switch_type'] == 'surprise'
            expected_mask = switch_data['switch_type'] == 'expected'
            
            if surprise_mask.sum() > 0:
                surprise_acc = 100. * np.mean(predicted[surprise_mask] == labels[surprise_mask])
            if expected_mask.sum() > 0:
                expected_acc = 100. * np.mean(predicted[expected_mask] == labels[expected_mask])
        
        results = {
            'switch_acc': switch_acc,
            'repeat_acc': repeat_acc,
            'switching_cost': switching_cost,
            'surprise_acc': surprise_acc,
            'expected_acc': expected_acc,
            'n_switches': switch_mask.sum(),
            'n_repeats': repeat_mask.sum(),
            'predictions': predicted,
            'labels': labels,
            'is_switch': is_switch
        }
        
        return results
    
    def evaluate_generalization(self, gen_test_data):
        """
        NEW: Evaluate on generalization test (novel combinations).
        """
        predicted, context_data = self._forward_pass(gen_test_data)
        labels = gen_test_data['label'].astype(int)
        
        overall_acc = 100. * np.mean(predicted == labels)
        
        # Per-context accuracy on novel combinations
        context_accs = {}
        for ctx_id in CONTEXT_MAP:
            mask = gen_test_data['context'] == ctx_id
            if mask.sum() > 0:
                acc = 100. * np.mean(predicted[mask] == labels[mask])
                context_accs[ctx_id] = acc
            else:
                context_accs[ctx_id] = 0.0
        
        results = {
            'overall_acc': overall_acc,
            'context_accs': context_accs,
            'predictions': predicted,
            'labels': labels
        }
        
        return results
    
    def evaluate_adversarial(self, adv_test_data):
        """
        NEW: Evaluate on adversarial test (misleading features).
        """
        predicted, context_data = self._forward_pass(adv_test_data)
        labels = adv_test_data['label'].astype(int)
        
        overall_acc = 100. * np.mean(predicted == labels)
        
        # Per-context accuracy with misleading features
        context_accs = {}
        for ctx_id in CONTEXT_MAP:
            mask = adv_test_data['context'] == ctx_id
            if mask.sum() > 0:
                acc = 100. * np.mean(predicted[mask] == labels[mask])
                context_accs[ctx_id] = acc
            else:
                context_accs[ctx_id] = 0.0
        
        results = {
            'overall_acc': overall_acc,
            'context_accs': context_accs,
            'predictions': predicted,
            'labels': labels
        }
        
        return results
    
    def extract_representations(self, test_data, max_samples=500):
        """
        Extract hidden layer representations for visualization.
        """
        n_samples = min(len(test_data['shape']), max_samples)
        indices = np.random.choice(len(test_data['shape']), n_samples, replace=False)
        
        shape = torch.FloatTensor(test_data['shape'][indices]).to(self.device)
        color = torch.FloatTensor(test_data['color'][indices]).to(self.device)
        size = torch.FloatTensor(test_data['size'][indices]).to(self.device)
        location_h = torch.FloatTensor(test_data['location_h'][indices]).to(self.device)
        location_v = torch.FloatTensor(test_data['location_v'][indices]).to(self.device)
        context = torch.FloatTensor(test_data['context'][indices]).to(self.device)
        
        with torch.no_grad():
            hidden = self.model.get_hidden_activations(shape, color, size, location_h, location_v, context)
            hidden = hidden.cpu().numpy()
        
        return hidden, context.cpu().numpy(), test_data['label'][indices]
    
    def plot_confusion_matrix(self, predictions, labels, context_data, save_path=None):
        """
        Plot confusion matrices for each context.
        """
        num_contexts = len(CONTEXT_MAP)
        fig, axes = plt.subplots(1, num_contexts, figsize=(5*num_contexts, 5))
        if num_contexts == 1:
            axes = [axes]
        
        for ctx_id, ax in zip(CONTEXT_MAP.keys(), axes):
            mask = context_data == ctx_id
            if mask.sum() == 0:
                continue
            
            cm = confusion_matrix(labels[mask], predictions[mask])
            
            fmt = 'd'
            class_labels = [f'C{i}' for i in range(CONTEXT_MAP[ctx_id]['num_classes'])]
            
            sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', ax=ax,
                        xticklabels=class_labels, yticklabels=class_labels, cbar=True)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            ax.set_title(f'{self.model_name} - {CONTEXT_MAP[ctx_id]["name"]} Context')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_representations(self, hidden, contexts, ground_truth_labels, max_points=500, save_path=None):
        """
        Visualization of global context separation and local class separability.
        """
        n_points = hidden.shape[0]
        if n_points > max_points:
            idx = np.random.choice(n_points, max_points, replace=False)
            hidden = hidden[idx]
            contexts = contexts[idx]
            ground_truth_labels = ground_truth_labels[idx]

        print(f"Computing t-SNE for {self.model_name}...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, n_points-1))
        tsne_results = tsne.fit_transform(hidden)

        num_contexts = len(CONTEXT_MAP)
        total_plots = 1 + num_contexts
        cols = 2
        rows = int(np.ceil(total_plots / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
        axes = axes.flatten()

        # Plot 1: Global view (colored by context)
        ax = axes[0]
        context_colors = plt.cm.get_cmap('Dark2', num_contexts)
        
        for ctx_id in CONTEXT_MAP.keys():
            mask = contexts == ctx_id
            if mask.sum() > 0:
                ax.scatter(
                    tsne_results[mask, 0],
                    tsne_results[mask, 1],
                    color=context_colors(ctx_id),
                    label=f"Ctx {ctx_id}: {CONTEXT_MAP[ctx_id]['name']}",
                    alpha=0.6,
                    s=18,
                )
        ax.set_title(f"{self.model_name} - Global Context Separation")
        ax.legend(title="Context")
        ax.grid(alpha=0.3)

        # Plots 2-N: Context-specific views (colored by class)
        for i, (ctx_id, ctx_info) in enumerate(CONTEXT_MAP.items(), start=1):
            ax = axes[i]
            ctx_mask = (contexts == ctx_id)
            K = ctx_info["num_classes"]
            cmap = plt.get_cmap("tab20", K)

            # Background: all points in gray
            ax.scatter(
                tsne_results[:, 0],
                tsne_results[:, 1],
                color="lightgray",
                alpha=0.15,
                s=8,
            )

            # Foreground: this context's points colored by class
            for class_value in range(K):
                class_mask = ctx_mask & (ground_truth_labels == class_value)
                
                if class_mask.sum() > 0:
                    ax.scatter(
                        tsne_results[class_mask, 0],
                        tsne_results[class_mask, 1],
                        color=cmap(class_value),
                        label=f"Class {class_value}",
                        alpha=0.9,
                        s=22,
                    )

            ax.set_title(f"{ctx_info['name']} Context - Class Separation")
            ax.legend(markerscale=1.2, title="True Class", fontsize=8)
            ax.grid(alpha=0.3)

        # Hide extra subplots
        for j in range(total_plots, len(axes)):
            axes[j].axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"t-SNE visualization saved to {save_path}")
        else:
            plt.show()

        plt.close()


def compare_models(results_dict, save_dir='results'):
    """
    Create comprehensive comparison plots across all models.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model_names = list(results_dict.keys())
    
    # Comparison 1: Standard vs Generalization vs Adversarial Accuracy
    fig, ax = plt.subplots(figsize=(12, 7))
    
    x = np.arange(len(model_names))
    width = 0.25
    
    standard_accs = [results_dict[m]['standard']['overall_acc'] for m in model_names]
    gen_accs = [results_dict[m].get('generalization', {}).get('overall_acc', 0) for m in model_names]
    adv_accs = [results_dict[m].get('adversarial', {}).get('overall_acc', 0) for m in model_names]
    
    ax.bar(x - width, standard_accs, width, label='Standard Test', alpha=0.8, color='blue')
    ax.bar(x, gen_accs, width, label='Generalization (Novel)', alpha=0.8, color='orange')
    ax.bar(x + width, adv_accs, width, label='Adversarial (Misleading)', alpha=0.8, color='red')
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Model Comparison: Test Accuracy Across Conditions')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in model_names])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison_test_conditions.png'), dpi=300)
    print(f"Test conditions comparison saved")
    plt.close()
    
    # Comparison 2: Switching costs across all conditions
    fig, ax = plt.subplots(figsize=(12, 7))
    
    switch_conditions = ['blocked', 'low', 'high', 'rapid', 'surprise']
    available_conditions = []
    
    for cond in switch_conditions:
        if all(f'switch_{cond}' in results_dict[m] for m in model_names):
            available_conditions.append(cond)
    
    for model_name in model_names:
        costs = [results_dict[model_name][f'switch_{cond}']['switching_cost'] 
                for cond in available_conditions]
        ax.plot(available_conditions, costs, marker='o', linewidth=2, 
               label=model_name.replace('_', ' ').title(), markersize=8)
    
    ax.set_xlabel('Switching Condition')
    ax.set_ylabel('Switching Cost (Repeat - Switch Acc, %)')
    ax.set_title('Model Comparison: Context Switching Costs')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison_switching_costs.png'), dpi=300)
    print(f"Switching costs comparison saved")
    plt.close()
    
    # Comparison 3: Per-context performance heatmap
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    test_types = ['standard', 'generalization', 'adversarial']
    test_labels = ['Standard Test', 'Generalization', 'Adversarial']
    
    for ax, test_type, label in zip(axes, test_types, test_labels):
        if test_type not in results_dict[model_names[0]]:
            ax.axis('off')
            continue
            
        data = []
        for model_name in model_names:
            row = []
            for ctx_id in CONTEXT_MAP:
                acc = results_dict[model_name][test_type]['context_accs'].get(ctx_id, 0)
                row.append(acc)
            data.append(row)
        
        data = np.array(data)
        ctx_labels = [CONTEXT_MAP[i]['name'] for i in CONTEXT_MAP]
        
        sns.heatmap(data, annot=True, fmt='.1f', cmap='RdYlGn', ax=ax,
                   xticklabels=ctx_labels, 
                   yticklabels=[m.replace('_', ' ').title() for m in model_names],
                   vmin=0, vmax=100, cbar_kws={'label': 'Accuracy (%)'})
        ax.set_title(f'{label}')
        ax.set_xlabel('Context')
        ax.set_ylabel('Model')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison_context_heatmap.png'), dpi=300)
    print(f"Context performance heatmap saved")
    plt.close()


def evaluate_all_models(data_dir='data', checkpoint_dir='checkpoints', save_dir='results'):
    """
    Evaluate all trained models comprehensively.
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*70)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*70 + "\n")
    
    # Load all test data
    print("Loading test datasets...")
    test_data = load_data(os.path.join(data_dir, 'test_data.npz'))
    
    # Switching tests
    switch_tests = {}
    for condition in ['blocked', 'low', 'high', 'rapid', 'surprise']:
        path = os.path.join(data_dir, f'test_switch_{condition}.npz')
        if os.path.exists(path):
            switch_tests[condition] = load_data(path)
            print(f"  ✓ Loaded {condition} switching test")
    
    # Generalization test
    gen_test = None
    gen_path = os.path.join(data_dir, 'test_generalization.npz')
    if os.path.exists(gen_path):
        gen_test = load_data(gen_path)
        print(f"  ✓ Loaded generalization test")
    
    # Adversarial test
    adv_test = None
    adv_path = os.path.join(data_dir, 'test_adversarial.npz')
    if os.path.exists(adv_path):
        adv_test = load_data(adv_path)
        print(f"  ✓ Loaded adversarial test")
    
    # Initialize models and evaluators
    models_config = {
        'baseline': (BaselineModel(), 'baseline_best.pth'),
        'context_conditional': (ContextConditionalModel(), 'context_conditional_best.pth'),
        'mixture_of_experts': (MixtureOfExpertsModel(), 'mixture_of_experts_best.pth')
    }
    
    all_results = {}
    
    for model_name, (model, checkpoint_file) in models_config.items():
        print(f"\n{'='*70}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*70}\n")
        
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
        
        if not os.path.exists(checkpoint_path):
            print(f"Warning: Checkpoint not found at {checkpoint_path}, skipping...")
            continue
        
        evaluator = ModelEvaluator(model, model_name, checkpoint_path, device)
        
        # Standard evaluation
        print("  [1/N] Running standard evaluation...")
        standard_results = evaluator.evaluate_standard(test_data)
        
        # Switching evaluations
        print("  [2/N] Running switching evaluations...")
        switch_results = {}
        for condition, data in switch_tests.items():
            switch_results[condition] = evaluator.evaluate_switching(data)
        
        # Generalization evaluation 
        gen_results = None
        if gen_test is not None:
            print("  [3/N] Running generalization evaluation (novel combinations)...")
            gen_results = evaluator.evaluate_generalization(gen_test)
        
        # Adversarial evaluation 
        adv_results = None
        if adv_test is not None:
            print("  [4/N] Running adversarial evaluation (misleading features)...")
            adv_results = evaluator.evaluate_adversarial(adv_test)
        
        # Extract representations
        print("  [5/N] Extracting representations...")
        hidden, contexts, stimuli = evaluator.extract_representations(test_data)
        
        # Generate plots
        model_save_dir = os.path.join(save_dir, model_name)
        os.makedirs(model_save_dir, exist_ok=True)
        
        print("  [6/N] Generating visualizations...")
        evaluator.plot_confusion_matrix(
            standard_results['predictions'],
            standard_results['labels'],
            test_data['context'],
            save_path=os.path.join(model_save_dir, 'confusion_matrix.png')
        )
        
        evaluator.plot_representations(
            hidden, contexts, stimuli,
            save_path=os.path.join(model_save_dir, 'representations_tsne.png')
        )
        
        # Store results
        all_results[model_name] = {
            'standard': standard_results,
        }
        
        for condition, results in switch_results.items():
            all_results[model_name][f'switch_{condition}'] = results
        
        if gen_results is not None:
            all_results[model_name]['generalization'] = gen_results
        
        if adv_results is not None:
            all_results[model_name]['adversarial'] = adv_results
        
        # Print summary
        print(f"\n   {model_name} Results:")
        print(f"    Standard Test: {standard_results['overall_acc']:.2f}%")
        if gen_results:
            print(f"    Generalization: {gen_results['overall_acc']:.2f}%")
        if adv_results:
            print(f"    Adversarial: {adv_results['overall_acc']:.2f}%")
        for ctx_id, info in CONTEXT_MAP.items():
            acc = standard_results['context_accs'].get(ctx_id, 0.0)
            print(f"    Context {ctx_id} ({info['name']}): {acc:.2f}%")
    
    # Compare all models
    print("\n" + "="*70)
    print("GENERATING COMPARISON PLOTS")
    print("="*70 + "\n")
    compare_models(all_results, save_dir)
    
    # Save numerical results
    results_summary = {}
    for model_name, results in all_results.items():
        context_accs_float = {
            f'context_{ctx_id}_acc': float(acc) 
            for ctx_id, acc in results['standard']['context_accs'].items()
        }
        
        model_summary = {
            'standard_test': {
                'overall_acc': float(results['standard']['overall_acc']),
                **context_accs_float,
                'confusion_rate': float(results['standard']['confusion_rate'])
            },
            'switching': {}
        }
        
        # Add switching results
        for key in results:
            if key.startswith('switch_'):
                condition = key.replace('switch_', '')
                model_summary['switching'][f'{condition}_cost'] = float(results[key]['switching_cost'])
                if results[key]['surprise_acc'] is not None:
                    model_summary['switching'][f'{condition}_surprise_acc'] = float(results[key]['surprise_acc'])
        
        # Add generalization results
        if 'generalization' in results:
            model_summary['generalization'] = {
                'overall_acc': float(results['generalization']['overall_acc']),
                **{f'context_{ctx_id}_acc': float(acc) 
                   for ctx_id, acc in results['generalization']['context_accs'].items()}
            }
        
        # Add adversarial results
        if 'adversarial' in results:
            model_summary['adversarial'] = {
                'overall_acc': float(results['adversarial']['overall_acc']),
                **{f'context_{ctx_id}_acc': float(acc) 
                   for ctx_id, acc in results['adversarial']['context_accs'].items()}
            }
        
        results_summary[model_name] = model_summary
    
    import json
    with open(os.path.join(save_dir, 'evaluation_summary.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)
    print(f"\nAll results saved to: {save_dir}/")
    print("\nKey Findings:")
    for model_name in results_summary:
        print(f"\n  {model_name.replace('_', ' ').title()}:")
        print(f"    Standard: {results_summary[model_name]['standard_test']['overall_acc']:.1f}%")
        if 'generalization' in results_summary[model_name]:
            print(f"    Generalization: {results_summary[model_name]['generalization']['overall_acc']:.1f}%")
        if 'adversarial' in results_summary[model_name]:
            print(f"    Adversarial: {results_summary[model_name]['adversarial']['overall_acc']:.1f}%")
    print("="*70 + "\n")
    
    return all_results


if __name__ == "__main__":
    results = evaluate_all_models(
        data_dir='data',
        checkpoint_dir='checkpoints',
        save_dir='results'
    )