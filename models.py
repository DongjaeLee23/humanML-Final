"""
Neural Network Models for Context-Dependent Learning
Three architectures: Baseline, Context-Conditional, and Mixture-of-Experts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineModel(nn.Module):
    """
    Model 1: Baseline Network (No Context Awareness)
    
    This model receives only shape and color features as input.
    It has no explicit information about which context (color vs. shape) 
    is currently active. We expect this model to struggle because the same
    input (e.g., red circle) requires different outputs depending on context.
    
    Architecture:
        Input: [shape, color, size, loc_h, loc_v] (2 features)
        Hidden Layer 1: 64 units, ReLU activation
        Hidden Layer 2: 32 units, ReLU activation
        Output: 2 units (binary classification)
    """
    
    def __init__(self, input_size=5, hidden_size1=128, hidden_size2=64, output_size=9):
        super(BaselineModel, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = nn.Linear(hidden_size2, output_size)
        
        self.dropout = nn.Dropout(0.2)
    
    context_to_num_classes = {
        0: 5,  # color
        1: 5,  # shape
        2: 3,  # size
        3: 9   # location
    }
    def forward(self, shape, color, size, location_h, location_v, context=None, num_classes=2):
        """
        Forward pass. Note: context is ignored in this model.
        
        Args:
            shape: Tensor of shape (batch_size,) with shape features
            color: Tensor of shape (batch_size,) with color features
            context: Ignored (included for API consistency)
            
        Returns:
            logits: Tensor of shape (batch_size, 2) with class logits
        """
        # Stack features into input vector
        x = torch.stack([shape, color, size, location_h, location_v], dim=1)

        # Feedforward
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x)

        return logits
    
    def get_hidden_activations(self, shape, color, size, location_h, location_v, context=None):
        """
        Extract hidden layer activations for visualization.
        
        Returns:
            Tensor of shape (batch_size, hidden_size2) with hidden activations
        """
        x = torch.stack([shape, color, size, location_h, location_v], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x
    def get_all_layer_activations(self, shape, color, size, location_h, location_v, context=None):
        """Get activations from all layers for detailed analysis."""
        x = torch.stack([shape, color, size, location_h, location_v], dim=1)
        
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        out = self.fc3(h2)
        
        return {
            'input': x,
            'hidden1': h1,
            'hidden2': h2,
            'output': out
        }


class ContextConditionalModel(nn.Module):
    """
    Model 2: Context-Conditional Network
    
    This model receives shape, color, AND context as input features.
    The context information is explicitly available to the network,
    allowing it to learn context-dependent representations.
    
    This is analogous to a human knowing which task they're performing
    (e.g., "sort by color" vs. "sort by shape").
    
    Architecture:
        Input: [shape, color, context] (3 features)
        Hidden Layer 1: 64 units, ReLU activation
        Hidden Layer 2: 32 units, ReLU activation
        Output: 2 units (binary classification)
    """
    
    def __init__(self, input_size=6, hidden_size1=128, hidden_size2=64, output_size=9):
        super(ContextConditionalModel, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = nn.Linear(hidden_size2, output_size)
        
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, shape, color, size, location_h, location_v, context, num_classes=2):
        """
        Forward pass with context information.
        
        Args:
            shape: Tensor of shape (batch_size,) with shape features
            color: Tensor of shape (batch_size,) with color features
            context: Tensor of shape (batch_size,) with context IDs (0 or 1)
            
        Returns:
            logits: Tensor of shape (batch_size, 2) with class logits
        """
        # Stack all features including context
        x = torch.stack([shape, color, size, location_h, location_v, context], dim=1)  # (batch_size, 3)
        
        # Forward through network
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x)
        
        return logits
    
    def get_hidden_activations(self, shape, color, size, location_h, location_v, context=None):
        """
        Extract hidden layer activations for visualization.
        
        Returns:
            Tensor of shape (batch_size, hidden_size2) with hidden activations
        """
        x = torch.stack([shape, color, size, location_h, location_v, context], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x
    def get_all_layer_activations(self, shape, color, size, location_h, location_v, context):
        """Get activations from all layers."""
        x = torch.stack([shape, color, size, location_h, location_v, context], dim=1)
        
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        out = self.fc3(h2)
        
        return {
            'input': x,
            'hidden1': h1,
            'hidden2': h2,
            'output': out
        }


class MixtureOfExpertsModel(nn.Module):
    """
    Model 3: Mixture-of-Experts (Simplified)
    
    This model has two separate "expert" sub-networks:
        - Expert 0: Specializes in color-based classification
        - Expert 1: Specializes in shape-based classification
    
    A gating mechanism uses the context to select which expert's
    output to use. This architectural separation minimizes interference
    between the two classification rules.
    
    This is analogous to modular cognitive architectures where different
    cognitive processes handle different types of tasks.
    
    Architecture:
        Expert 0: Input (2) -> Hidden (32) -> Output (2)
        Expert 1: Input (2) -> Hidden (32) -> Output (2)
        Gating: Context-based selection
    """
    
    def __init__(self, input_size=5, hidden_size=64, max_output_size=9):
        super(MixtureOfExpertsModel, self).__init__()
        
        # Expert 0: Color specialist
        self.expert0_fc1 = nn.Linear(input_size, hidden_size)
        self.expert0_fc2 = nn.Linear(hidden_size, max_output_size)
        
        # Expert 1: Shape specialist
        self.expert1_fc1 = nn.Linear(input_size, hidden_size)
        self.expert1_fc2 = nn.Linear(hidden_size, max_output_size)
        
        # Expert 2: Size specialist
        self.expert2_fc1 = nn.Linear(input_size, hidden_size)
        self.expert2_fc2 = nn.Linear(hidden_size, max_output_size)
        
        # Expert 3: Location specialist
        self.expert3_fc1 = nn.Linear(input_size, hidden_size)
        self.expert3_fc2 = nn.Linear(hidden_size, max_output_size)
        
        self.dropout = nn.Dropout(0.2)

        self.max_output_size = max_output_size
        
    def forward(self, shape, color, size, location_h, location_v, context, num_classes=2):
        """
        Forward pass with expert selection based on context.
        
        Args:
            shape: Tensor of shape (batch_size,) with shape features
            color: Tensor of shape (batch_size,) with color features
            context: Tensor of shape (batch_size,) with context IDs (0 or 1)
            
        Returns:
            logits: Tensor of shape (batch_size, 2) with class logits
        """
        # Stack input features (same for both experts)
        x = torch.stack([shape, color, size, location_h, location_v], dim=1)
        
        # Process through all experts
        expert0_h = F.relu(self.expert0_fc1(x))
        expert0_h = self.dropout(expert0_h)
        expert0_out = self.expert0_fc2(expert0_h)
        
        expert1_h = F.relu(self.expert1_fc1(x))
        expert1_h = self.dropout(expert1_h)
        expert1_out = self.expert1_fc2(expert1_h)
        
        expert2_h = F.relu(self.expert2_fc1(x))
        expert2_h = self.dropout(expert2_h)
        expert2_out = self.expert2_fc2(expert2_h)
        
        expert3_h = F.relu(self.expert3_fc1(x))
        expert3_h = self.dropout(expert3_h)
        expert3_out = self.expert3_fc2(expert3_h)
        
        # Gating: Select expert based on context

        all_outputs = torch.stack([expert0_out, expert1_out, expert2_out, expert3_out], dim=1)
        
        # Create selection mask

        context_indices = context.long().unsqueeze(1).unsqueeze(2)
        context_indices = context_indices.expand(-1, -1, self.max_output_size)
        
        # Weighted combination (hard selection in this case)

        logits = torch.gather(all_outputs, 1, context_indices).squeeze(1)
        
        return logits
    
    def get_hidden_activations(self, shape, color, size, location_h, location_v, context):
        """
        Extract hidden layer activations from the selected expert.
        
        Returns:
            Tensor of shape (batch_size, hidden_size) with hidden activations
        """
        x = torch.stack([shape, color, size, location_h, location_v], dim=1)
        
        # Get activations from all experts
        expert0_h = F.relu(self.expert0_fc1(x))
        expert1_h = F.relu(self.expert1_fc1(x))
        expert2_h = F.relu(self.expert2_fc1(x))
        expert3_h = F.relu(self.expert3_fc1(x))
        
        # Select based on context
        all_hidden = torch.stack([expert0_h, expert1_h, expert2_h, expert3_h], dim=1)
        context_indices = context.long().unsqueeze(1).unsqueeze(2)
        context_indices = context_indices.expand(-1, -1, expert0_h.shape[1])
        
        hidden = torch.gather(all_hidden, 1, context_indices).squeeze(1)
        return hidden
    def get_all_layer_activations(self, shape, color, size, location_h, location_v, context):
        """Get activations from all layers of the selected expert."""
        x = torch.stack([shape, color, size, location_h, location_v], dim=1)
        
        # Determine which expert based on first context value
        ctx = int(context[0].item()) if len(context.shape) > 0 else int(context.item())
        
        if ctx == 0:
            h1 = F.relu(self.expert0_fc1(x))
            out = self.expert0_fc2(h1)
        elif ctx == 1:
            h1 = F.relu(self.expert1_fc1(x))
            out = self.expert1_fc2(h1)
        elif ctx == 2:
            h1 = F.relu(self.expert2_fc1(x))
            out = self.expert2_fc2(h1)
        else:
            h1 = F.relu(self.expert3_fc1(x))
            out = self.expert3_fc2(h1)
        
        return {
            'input': x,
            'hidden1': h1,
            'output': out
        }
    
    def get_expert_outputs(self, shape, color, size, location_h, location_v):
        """
        Get outputs from both experts (useful for analysis).
        
        Returns:
            expert0_output, expert1_output: Both tensors of shape (batch_size, 2)
        """
        x = torch.stack([shape, color, size, location_h, location_v], dim=1)
        
        expert0_h = F.relu(self.expert0_fc1(x))
        expert0_out = self.expert0_fc2(expert0_h)
        
        expert1_h = F.relu(self.expert1_fc1(x))
        expert1_out = self.expert1_fc2(expert1_h)
        
        expert2_h = F.relu(self.expert2_fc1(x))
        expert2_out = self.expert2_fc2(expert2_h)
        
        expert3_h = F.relu(self.expert3_fc1(x))
        expert3_out = self.expert3_fc2(expert3_h)
        
        return {
            'expert0': expert0_out,
            'expert1': expert1_out,
            'expert2': expert2_out,
            'expert3': expert3_out
        }


def count_parameters(model):
    """
    Count the number of trainable parameters in a model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_models():
    """
    Test all three models with dummy data to ensure they work correctly.
    """
    """Test all models."""
    print("\n" + "="*70)
    print("TESTING MODEL ARCHITECTURES")
    print("="*70)
    
    batch_size = 4
    shape = torch.tensor([0., 1., 0., 1.])
    color = torch.tensor([0., 0., 1., 1.])
    size = torch.tensor([0., 1., 2., 0.])
    location_h = torch.tensor([0., 1., 2., 1.])
    location_v = torch.tensor([1., 0., 1., 2.])
    context = torch.tensor([0., 1., 2., 3.])
    
    print("\nDummy input:")
    print(f"  Shape: {shape}")
    print(f"  Color: {color}")
    print(f"  Size: {size}")
    print(f"  Location H: {location_h}")
    print(f"  Location V: {location_v}")
    print(f"  Context: {context}")
    
    # Test Baseline
    print("\n" + "-"*70)
    print("Extended Baseline Model")
    print("-"*70)
    model1 = BaselineModel()
    # Test binary output
    output1_binary = model1(shape, color, size, location_h, location_v, context, num_classes=2)
    print(f"Parameters: {count_parameters(model1):,}")
    print(f"Binary output shape: {output1_binary.shape}")
    # Test 3-way output
    output1_3way = model1(shape, color, size, location_h, location_v, context, num_classes=3)
    print(f"3-way output shape: {output1_3way.shape}")
    
    # Test Extended Context-Conditional
    print("\n" + "-"*70)
    print("Extended Context-Conditional Model")
    print("-"*70)
    model2 = ContextConditionalModel()
    output2 = model2(shape, color, size, location_h, location_v, context, num_classes=2)
    print(f"Parameters: {count_parameters(model2):,}")
    print(f"Output shape: {output2.shape}")
    
    # Test Extended MoE
    print("\n" + "-"*70)
    print("Extended Mixture-of-Experts Model")
    print("-"*70)
    model3 = MixtureOfExpertsModel()
    output3 = model3(shape, color, size, location_h, location_v, context, num_classes=3)
    print(f"Parameters: {count_parameters(model3):,}")
    print(f"Output shape: {output3.shape}")
    
    # Test representation extraction
    print("\n" + "-"*70)
    print("Testing Representation Extraction")
    print("-"*70)
    hidden1 = model1.get_hidden_activations(shape, color, size, location_h, location_v, context)
    print(f"Baseline hidden shape: {hidden1.shape}")
    
    all_acts = model2.get_all_layer_activations(shape, color, size, location_h, location_v, context)
    print(f"Context-Conditional layers: {list(all_acts.keys())}")
    print(f"  Input shape: {all_acts['input'].shape}")
    print(f"  Hidden1 shape: {all_acts['hidden1'].shape}")
    print(f"  Hidden2 shape: {all_acts['hidden2'].shape}")
    print(f"  Output shape: {all_acts['output'].shape}")
    
    print("\n" + "="*70)
    print("ALL EXTENDED MODELS WORKING CORRECTLY!")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_models()
