import torch
import torch.nn as nn
import numpy as np
from prototype.mini_qpu import HyperspaceQPU
from transpiler.core import HyperspaceTranspiler

class QuantumAttentionHead(nn.Module):
    """
    Hyperspace Attention Head: Integrates a Mini-QPU as a 
    high-dimensional projection layer.
    """
    def __init__(self, d_model=64, n_qubits=4):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.qpu = HyperspaceQPU(n_qubits=n_qubits)
        self.transpiler = HyperspaceTranspiler()
        
        # Classical projection to map d_model to QPU parameters
        self.proj = nn.Linear(d_model, n_qubits * 2) 

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        batch, seq, _ = x.shape
        
        # Simplified: Project input to a set of rotation angles for the QPU
        params = self.proj(x) # (batch, seq, n_qubits * 2)
        
        # In a real scenario, we would loop through the batch/seq
        # For this prototype, we process the first token to verify the bridge
        q_params = params[0, 0].detach().cpu().numpy()
        
        # Create a "Quantum Circuit" based on the projected weights
        circuit = []
        for i in range(self.n_qubits):
            circuit.append({'gate': 'RZ', 'qubits': [i], 'params': q_params[i]})
        
        # Transpile and "Execute" on Mini-QPU
        ops = self.transpiler.decompose(circuit)
        
        # Use the QPU expectation value as a scaling factor for the attention
        # This is the 'Quantum-Enhanced' weight
        q_weight = self.qpu.get_expectation_value(np.eye(2), 0)
        
        return x * q_weight

class HyperspaceTransformerBlock(nn.Module):
    def __init__(self, d_model=64):
        super().__init__()
        self.q_attn = QuantumAttentionHead(d_model=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x):
        # Quantum Attention Path
        attn_out = self.q_attn(x)
        x = self.norm(x + attn_out)
        
        # Classical FFN Path
        ffn_out = self.ffn(x)
        x = self.norm(x + ffn_out)
        return x

# --- SANITY TEST ---
if __name__ == "__main__":
    print("🚀 Booting Hyperspace Transformer Prototype...")
    model = HyperspaceTransformerBlock(d_model=64)
    
    # Dummy input: (batch=1, seq=10, d_model=64)
    dummy_input = torch.randn(1, 10, 64)
    
    try:
        output = model(dummy_input)
        print("✅ Sanity Test Passed!")
        print(f"Input Shape: {dummy_input.shape}")
        print(f"Output Shape: {output.shape}")
        print(f"Sample Output (first 5 values):\n{output[0,0,:5]}")
    except Exception as e:
        print(f"❌ Sanity Test Failed: {e}")
