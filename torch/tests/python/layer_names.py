"""The parameter names of the networks in examples/python, in PyTorch's order.

The twin of torch/tests/layer-names-parity-test.rkt. Each script's
definitions are read without the training that follows them, its networks are
built, at SMALL sizes where the script's constants allow, and the names
named_parameters() gives them are printed as PyTorch spells them. The renames
to the Racket names are the Racket test's.

A script whose imports this Python lacks is reported as null.
"""
import ast
import json
import os

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "..", "examples", "python")

NETWORKS = {
    "04_mlp.py": {"mlp": "MLP(4, 8, 2)"},
    "05_mnist.py": {"convnet": "convnet()"},
    "06_gpt.py": {"gpt": "GPT(5)"},
    "07_asr.py": {"asr": "ASR(5)"},
    "08_diffusion.py": {
        "unet": "UNet(base=32, mults=(1, 2), blocks=1, attention=(16,))",
        "conditional-unet": "UNet(base=32, mults=(1, 2), blocks=1, "
                            "attention=(16,), classes=3)"},
    "09_resnet.py": {"resnet": "ResNet(base=4)"},
    "10_dcgan.py": {"generator": "Generator()",
                    "discriminator": "Discriminator()"},
    "11_vae.py": {"vae": "VAE()"},
    "12_char_rnn.py": {"char-rnn": "CharRNN(5)"},
    "13_translation.py": {"seq2seq": "Seq2Seq(5, 6)"},
    "18_vit.py": {"vit": "ViT()"},
    "19_dino.py": {"dino": "DINO()"},
    "20_fashion_mnist.py": {"fashion-classifier": "FashionClassifier()"},
}
SMALL = {"19_dino.py": {"DIM": 8, "DEPTH": 2, "HEADS": 2, "HEAD_HIDDEN": 16,
                        "BOTTLENECK": 8, "PROTOTYPES": 16}}

# 18_vit.py reads the path of its initial weights as it is defined
os.environ.setdefault("RKTORCH_VIT_INIT", "")


def is_constant(node):
    return isinstance(node, ast.Assign) and all(
        isinstance(name, ast.Name) and name.id.isupper()
        for target in node.targets
        for name in (target.elts if isinstance(target, ast.Tuple)
                     else [target]))


def definitions(script):
    path = os.path.join(EXAMPLES, script)
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    tree.body = [node for node in tree.body if is_constant(node) or isinstance(
        node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
    module = {"__name__": script, "__file__": path}
    exec(compile(tree, path, "exec"), module)
    module.update(SMALL.get(script, {}))
    return module


def names(script, networks):
    try:
        module = definitions(script)
    except ModuleNotFoundError:
        return {network: None for network in networks}
    return {network: [name for name, _ in
                      eval(make, module).named_parameters()]
            for network, make in networks.items()}


print(json.dumps({network: found
                  for script, networks in NETWORKS.items()
                  for network, found in names(script, networks).items()}))
