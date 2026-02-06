===================================README========================================

1 Creare un ambiente virtuale all'interno della cartella che contiene questo file

2 Installare le librerie necessarie:

    pip install torch torchvision pandas Pillow numpy tensorboard gdown pyyaml

3 Posizionarsi nella cartella dataset:

    cd dataset

4 Scaricare mini-imagenet:

    gdown https://drive.google.com/uc?id=1HkgrkAwukzEZA0TpO7010PkAOREb2Nuk

5 Decomprimere il file scaricato:

    unzip *.zip

6 Lanciare mini_tool.py (serve a dividere correttamente il dataset):
    
    python mini_tool.py

6.5 Tornare nella cartella principale

7 Esperimenti:

    1 Le configurazioni degli esperimenti si trovano in 
    
      maml_config.yaml
    
    1.1 Per replicare gli esperimenti Finn et al. 2017 (ovvero su CNN):
    
      aprire maml_config.yaml e sostituire i campi 
      
      "model" 
      "inner_lr"
      "meta_lr"
      
      con i valori commentati
      
    2 per lanciare gli esperimenti 5way1shot 5way5shot su ViT 
      (con la config. originale):
        
        python maml_experiments.py

    3 per eseguire uno solo dei due esperimenti aggiungere:

        --experiment 5way_1shot

        o

        --experiment 5way_5shot

