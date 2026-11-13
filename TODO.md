## DLVR TODO list
this is a list to remember and coordinate - put a note if ur working on something and if/how it is done

- [ ] Sanity checks/pre-processing
  - [ ] image duplication see kaggle discussion
  - [ ] ...
  - [x] on kaggle it says some stuff about the masks having different encodings (P vs. L), should deal with that and make sure images and masks are read correctly, standardize color channels
    - [ ] fasc images are more fine grained...
  - [ ] ~some of the test images are not .tifs?~
  - [ ] ~if we want to follow the challenge we need to actually get the target metrics from the data and then add a regression head & edit the loss function~
- [x] Training
  - [x] get cuda to work
    - [x] are we transferring everything to GPU? (model yes, but all tensors?)
  - [x] is the loop supposed to train so slow?
  - [x] memory optimization
  - [x] loss function
    - [x] does it work as intended?
    - [x] BCE loss or BCE with logits???
    - [ ] look at class imbalance further
    - [x] replace dice with torchmetrics dice
    - [ ] ~regression head to get angle thickness etc metrics? needs more stuff added to loss - multitask loss~
  - [x] get training loop to work - baseline!!!!!!!
  - [ ] weight initialization - how to do it, should we experiment?
  - [x] batch normalization - is being done in UNet architecture, but should we experiment?
  - [x] normalization - when, why, implement
    - [x] have to get mean and sd over whole dataset, then use it to normalize in the dataloader (currently being done by image mean and sd but that's not correct)
  - [x] learning rate - experiment? - 0.5 is too high
    - [x] scheduling - stepLR, on plateau, ...
  - [x] wtf does the batch size do and what should it be (8 right now)
  - [x] how many epochs to use?
- [ ] Experimenting - follow the schema to test model improvements
   - [ ] SHOULD WE TEST ON FASC??? GIVES ANOTHER ANGLE TO EVALUATE
  - [x] !!! set up experiment log (cool and robust) w/ 3 seeds etc
     - [ ] we can't train on the same images because they don't match (at least by index/filename), so can't really do multitask training??? but we could train two different models and see how they perform? idk like to see if this approach that we're testing on aponeurosis would work for fascicles. (see lab 6)
  - [ ] data augmentation
  - [ ] training params
  - [ ] GAP layers and shit??
  - [ ] attention
  - [ ] dense connections
  - [ ] regularization
    - [ ] dropout
    - [ ] early stopping
    - [ ] ...
- [ ] Model Performance
  - [ ] TODO: look into more ways to improve network
  - [x] plot loss curve
  - [x] get accuracy, F1, precision, recall scores
     - [ ] look at all images individually, plot especially ones with bad scores
    - [ ] get ROC curve
  - [ ] ...
  - [x] how do we evaluate on the val set?? there are no masks included?
  - [ ] ~~we need to get the angles and shit from the final prediction~~
- [ ] Organizational
  - [x] sort into source folder/scripts 
  - [x] make training script instead of jnb
  - [ ] jnb for evaluation/result plotting



### for the report/notes on what we're doing
- [ ] introduction
- [ ] figures
- [ ] bibliography
  - [ ] problem explanation
  - [ ] muscle structure background and example on ultrasound image
- [ ] literature
- [ ] methods
  - [ ] what is a unet and why is it cool (introduction?)
  - [ ] loss function
    - [ ] our model structure
  - [ ] dataloading
    - [ ] class imbalance
    - [ ] ~multitask loss

  - [ ] experiments
    - [ ] learning rate, scheduling
    - [ ] data augmentation
    - [ ] regularization
    - [ ] attention?
    - [ ] dense connections?
    - [ ] further?
  - [ ] technical limitations
    - [ ] e.g. can only train for so many epochs, most experiments done with only 1 seed, limited number of experiments that can be run

