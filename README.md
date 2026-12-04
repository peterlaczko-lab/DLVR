# Deep Learning for Visual Recognition 2026 Course Project
### Skeletal Muscle Architecture Analysis from Ultrasound Imaging
Muscle architecture metrics are used to study muscle mechanics in biomechanics, sports science and clinical settings.
Current methods for analyzing muscle architecture generally rely on manual annotation of muscle structures in Ultrasound imaging. These methods are time-consuming and manual annotations can be subjective.
Establishing computer vision benchmarks for identifying and analyzing muscle structures from ultrasound images has the potential to simplify this process.

In this project, we implement a custom UNet architecture to identify aponeurosis and fascicle structures from ultrasound images, and investigate improvement approaches such as different optimizers, learning rate schedulers, regularization and data augmentation. We also implement and evaluate two different attention mechanisms.

We find that using the AdamW optimizer greatly improves performance over SGD, and find minor improvements from data augmentation and plateau LR schedulers. The attention architectures were not successful in our experiments.

### Source Data
The data and task were sourced from the Kaggle [*UMUD Challenge: Muscle Architecture in Ultrasound Data*](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/overview).\
Data can be downloaded as .zip at this [link](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/data)\
The challenge and data arose from *Fully Automated Analysis of Muscle Architecture from B-Mode Ultrasound Images with DL_Track_US* [(Ritsche et al., 2024)](https://www.umbjournal.org/article/S0301-5629(23)00342-3/fulltext)

### Environment setup
A conda environment with all required packages can be initialized with
```
conda create --file environment.yml
```