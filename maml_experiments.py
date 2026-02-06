import torch
import torch.nn as nn
import time
import os
import random
import numpy as np
import argparse
import yaml
from maml import Maml
from finn_cnn import Finn_CNN
from maml_runner import Maml_Runner
from maml_logger import Maml_Logger
from meta_dataset import Meta_Dataset
from torch.utils.data import DataLoader
from torchvision.models.vision_transformer import VisionTransformer

def load_config(config_path="maml_config.yaml"):
    """
    Carica la configurazione dal file YAML
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
        print(f"Configurazione caricata da: {config_path}")
        return config
    except FileNotFoundError:
        print(f"Errore: File di configurazione {config_path} non trovato")
        raise
    except yaml.YAMLError as e:
        print(f"Errore nel parsing del file YAML: {e}")
        raise

def get_mini_vit(num_classes=5, config=None):
    """
    Crea un modello ristretto di ViT usando i parametri dal config YAML
    """
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    
    # Usa i parametri dal config se disponibili, altrimenti valori di default
    vit_config = config.get('vit_model', {}) if config else {}
    
    mini_vit = VisionTransformer(
        image_size=vit_config.get('image_size', 84),   
        patch_size=vit_config.get('patch_size', 7),   
        num_layers=vit_config.get('num_layers', 2),    
        num_heads=vit_config.get('num_heads', 2),     
        hidden_dim=vit_config.get('hidden_dim', 128),  
        mlp_dim=vit_config.get('mlp_dim', 256),     
        dropout=vit_config.get('dropout', 0.3),
        attention_dropout=vit_config.get('attention_dropout', 0.15),
        num_classes=num_classes
    )
    return mini_vit

def set_seed(seed):
    """
    Imposta tutti i seed per la riproducibilità
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Seed impostato a {seed}")

def collate_fn(batch):
    """
    Serve a ritornare i batch come una lista
    """
    return batch

def run_experiment(experiment_name, config, exp_config):
    """
    Esegue un esperimento MAML con i parametri specificati dal config
    """
    print(f"\n{'='*80}")
    print(f"INIZIALIZZAZIONE ESPERIMENTO: {experiment_name}")
    print(f"Configurazione: {exp_config['n_way']}-way {exp_config['k_shot']}-shot, batch_size={exp_config['batch_size']}, gradient_steps={exp_config['gradient_steps']}")
    print(f"{'='*80}\n")
    
    # Percorsi dei dataset
    root_dir = os.getcwd()
    train_dir = f"{root_dir}/dataset/images/train"
    val_dir = f"{root_dir}/dataset/images/val"
    test_dir = f"{root_dir}/dataset/images/test"

    # Configurazione modello
    model_config = config["model"]
    
    # Configurazione dataset
    dataset_config = config['dataset']
    
    # Si inizializzano i dataset
    train_dataset = Meta_Dataset(
        train_dir, 
        mode="train",
        n_way=exp_config['n_way'], 
        k_shot=exp_config['k_shot'], 
        query_dim=dataset_config['query_dim'], 
        n_task=dataset_config['train']['n_task'], 
        seed=dataset_config['train']['seed']
    )
    val_dataset = Meta_Dataset(
        val_dir, 
        mode="val",
        n_way=exp_config['n_way'], 
        k_shot=exp_config['k_shot'], 
        query_dim=dataset_config['query_dim'], 
        n_task=dataset_config['val']['n_task'], 
        seed=dataset_config['val']['seed']
    )
    test_dataset = Meta_Dataset(
        test_dir, 
        mode="test", 
        n_way=exp_config['n_way'], 
        k_shot=exp_config['k_shot'], 
        query_dim=dataset_config['query_dim'], 
        n_task=dataset_config['test']['n_task'], 
        seed=dataset_config['test']['seed']
    )
    
    # Configurazione dataloader
    dataloader_config = config['dataloader']
    
    # Si creano i dataloader
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=exp_config['batch_size'], 
        shuffle=dataloader_config['shuffle'], 
        num_workers=dataloader_config['num_workers'], 
        collate_fn=collate_fn, 
        pin_memory=dataloader_config['pin_memory']
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=exp_config['batch_size'], 
        shuffle=dataloader_config['shuffle'], 
        num_workers=dataloader_config['num_workers'], 
        collate_fn=collate_fn, 
        pin_memory=dataloader_config['pin_memory']
    )
    test_dataloader = DataLoader(
        test_dataset, 
        batch_size=exp_config['batch_size'], 
        shuffle=dataloader_config['shuffle'], 
        num_workers=dataloader_config['num_workers'], 
        collate_fn=collate_fn, 
        pin_memory=dataloader_config['pin_memory']
    )
    
    # Viene inizializzato il modello, specificando il numero di classi
    model = get_mini_vit(num_classes=exp_config['n_way'], config=config) if model_config=="vit" else Finn_CNN(num_classes=5)
    
    # Si ottiene il device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Utilizzo dispositivo: {device}")
    
    # Crea log_dir
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = f"{config['general']['log_dir_prefix']}_{experiment_name}_{timestamp}"
    
    # Viene creata l'istanza di MAML_Runner per l'esperimento
    maml_runner = Maml_Runner(
        model=model,
        gradient_steps=exp_config['gradient_steps'],
        test_gradient_steps=exp_config['test_gradient_steps'],
        lr=exp_config['lr'],
        meta_lr=exp_config['meta_lr'],
        log_dir=log_dir,
        experiment_name=experiment_name 
    )
    
    # Si addestra il modello
    trained_model = maml_runner.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        n_epochs=exp_config['n_epochs'],
        val_freq=exp_config['val_freq']
    )
    
    # Viene salvato il modello
    os.makedirs(config['general']['model_dir'], exist_ok=True)
    model_path = f"{config['general']['model_dir']}/maml_vit_{experiment_name}.pth"
    torch.save(trained_model.state_dict(), model_path)
    print(f"Modello salvato in: {model_path}")
    
    # Si testa il modello
    print(f"Test del modello {experiment_name}...")
    os.makedirs(config['general']['results_dir'], exist_ok=True)
    results_path = f"{config['general']['results_dir']}/maml_vit_{experiment_name}_results.pth"
    accuracy, confidence_interval = maml_runner.test(
        test_dataloader=test_dataloader,
        n_test_tasks=exp_config['n_test_tasks'], 
        save_path=results_path
    )
    
    print(f"Risultati esperimento {experiment_name}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Intervallo di confidenza al 95%: {confidence_interval}")
    
    return accuracy, confidence_interval

def run_experiments(experiment="both", config_path="maml_config.yaml", custom_params=None):
    """
    Funzione per eseguire esperimenti utilizzando configurazione YAML
    """
    # Carica la configurazione
    config = load_config(config_path)
    
    # Si creano le cartelle dei modelli e dei risultati
    os.makedirs(config['general']['model_dir'], exist_ok=True)
    os.makedirs(config['general']['results_dir'], exist_ok=True)
    
    # Imposta il seed
    if custom_params and custom_params.get('seed') is not None:
        seed = custom_params['seed']
    else:
        seed = config['general']['seed']

    
    results = {}
    
    # Esecuzione esperimento 5-way 1-shot
    if experiment in ['5way_1shot', 'both']:
        exp_name = "5way_1shot"
        exp_config = config['experiments'][exp_name].copy()
        
        # Sovrascrive con parametri custom se forniti
        if custom_params:
            exp_config.update({k: v for k, v in custom_params.items() if v is not None and k != 'seed'})
        
        accuracy1, confidence_interval1 = run_experiment(exp_name, config, exp_config)
        results[exp_name] = (accuracy1, confidence_interval1)
    
    # Esecuzione esperimento 5-way 5-shot
    if experiment in ['5way_5shot', 'both']:
        exp_name = "5way_5shot"
        exp_config = config['experiments'][exp_name].copy()
        
        # Sovrascrive con parametri custom se forniti
        if custom_params:
            exp_config.update({k: v for k, v in custom_params.items() if v is not None and k != 'seed'})
        
        accuracy2, confidence_interval2 = run_experiment(exp_name, config, exp_config)
        results[exp_name] = (accuracy2, confidence_interval2)
    
    # Rapporto finale
    if experiment == 'both' and len(results) == 2:
        print("\n" + "="*50)
        print("RISULTATI COMPARATIVI")
        print("="*50)
        print(f"5-way 1-shot Accuracy: {results['5way_1shot'][0]:.4f}, CI: {results['5way_1shot'][1]}")
        print(f"5-way 5-shot Accuracy: {results['5way_5shot'][0]:.4f}, CI: {results['5way_5shot'][1]}")
    
    return results

def run_custom_experiment(name, config_path="maml_config.yaml", custom_params=None):
    """
    Esegue un esperimento personalizzato
    """
    # Carica la configurazione
    config = load_config(config_path)
    
    # Si creano le cartelle dei modelli e dei risultati
    os.makedirs(config['general']['model_dir'], exist_ok=True)
    os.makedirs(config['general']['results_dir'], exist_ok=True)
    
    # Imposta il seed
    if custom_params and custom_params.get('seed') is not None:
        seed = custom_params['seed']
    else:
        seed = config['general']['seed']

    
    # Usa configurazione custom o quella di default
    if 'custom_experiment' in config:
        exp_config = config['custom_experiment'].copy()
    else:
        exp_config = config['experiments']['5way_1shot'].copy()
    
    # Sovrascrive con parametri custom se forniti
    if custom_params:
        exp_config.update({k: v for k, v in custom_params.items() if v is not None and k != 'seed'})
    
    print(f"\nEsecuzione esperimento personalizzato: {name}")
    print(f"Configurazione: {exp_config['n_way']}-way {exp_config['k_shot']}-shot, batch_size={exp_config['batch_size']}")
    print(f"gradient_steps={exp_config['gradient_steps']}, test_gradient_steps={exp_config['test_gradient_steps']}, n_epochs={exp_config['n_epochs']}\n")
    
    accuracy, confidence_interval = run_experiment(name, config, exp_config)
    
    print(f"\nRisultati esperimento {name}:")
    print(f"Accuracy: {accuracy:.4f}, CI: {confidence_interval}")
    
    return accuracy, confidence_interval

def parse_arguments():
    """
    Configura e analizza gli argomenti da linea di comando
    """
    parser = argparse.ArgumentParser(description='Esperimenti MAML con ViT su Mini-ImageNet')
    
    # Argomenti generali
    parser.add_argument('--experiment', type=str, default='both', choices=['5way_1shot', '5way_5shot', 'both', 'custom'],
                        help='Tipo di esperimento da eseguire (default: both)')
    parser.add_argument('--config', type=str, default='maml_config.yaml',
                        help='Percorso del file di configurazione YAML (default: maml_config.yaml)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Seed per la riproducibilità (default: da config)')
    
    # Parametri personalizzati per sovrascrivere la configurazione
    parser.add_argument('--n_way', type=int, default=None,
                        help='Numero di classi per task (default: da config)')
    parser.add_argument('--k_shot', type=int, default=None,
                        help='Numero di esempi per classe (default: da config)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Dimensione del batch (default: da config)')
    parser.add_argument('--gradient_steps', type=int, default=None,
                        help='Numero di step del gradiente (default: da config)')
    parser.add_argument('--test_gradient_steps', type=int, default=None,
                        help='Numero di step del gradiente in fase di test (default: da config)')
    parser.add_argument('--n_epochs', type=int, default=None,
                        help='Numero di epoche (default: da config)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (default: da config)')
    parser.add_argument('--meta_lr', type=float, default=None,
                        help='Meta learning rate (default: da config)')
    parser.add_argument('--name', type=str, default=None,
                        help='Nome personalizzato per esperimento custom')
    
    return parser.parse_args()

def main():
    """
    Funzione principale per eseguire esperimenti da terminale
    """
    args = parse_arguments()
    
    # Prepara i parametri personalizzati
    custom_params = {
        'seed': args.seed,
        'n_way': args.n_way,
        'k_shot': args.k_shot,
        'batch_size': args.batch_size,
        'gradient_steps': args.gradient_steps,
        'test_gradient_steps': args.test_gradient_steps,
        'n_epochs': args.n_epochs,
        'lr': args.lr,
        'meta_lr': args.meta_lr
    }
    
    if args.experiment == 'custom':
        # Si esegue un esperimento personalizzato
        if args.name is None:
            custom_name = f"{args.n_way or 5}way_{args.k_shot or 1}shot_custom"
        else:
            custom_name = args.name
        
        run_custom_experiment(custom_name, args.config, custom_params)
    else:
        # Si eseguono gli esperimenti standard
        results = run_experiments(
            experiment=args.experiment,
            config_path=args.config,
            custom_params=custom_params
        )

if __name__ == "__main__":
    main()
