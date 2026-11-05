## DLVR TODO list
this is a list to remember and coordinate - put a note if ur working on something and if/how it is done

- [ ] Sanity checks/pre-processing
  - [ ] image duplication see kaggle discussion
  - [ ] ...
  - [x] on kaggle it says some stuff about the masks having different encodings (P vs. L), should deal with that and make sure images and masks are read correctly, standardize color channels
    - [ ] fasc images are more fine grained...
  - [ ] some of the test images are not .tifs?
    
  - [ ] if we want to follow the challenge we need to actually get the target metrics from the data and then add a regression head & edit the loss function 
- [ ] Training
  - [x] get cuda to work
    - [x] are we transferring everything to GPU? (model yes, but all tensors?)
  - [x] is the loop supposed to train so slow?
  - [ ] memory optimization
  - [ ] loss function
    - [ ] does it work as intended?
    - [x] BCE loss or BCE with logits???
    - [ ] look at class imbalance further
    - [ ] replace dice with torchmetrics dice
    - [ ] regression head to get angle thickness etc metrics? needs more stuff added to loss - multitask loss
  - [x] get training loop to work - baseline!!!!!!!
  - [ ] weight initialization - how to do it, should we experiment?
  - [x] batch normalization - is being done in UNet architecture, but should we experiment?
  - [x] normalization - when, why, implement
    - [x] have to get mean and sd over whole dataset, then use it to normalize in the dataloader (currently being done by image mean and sd but that's not correct)
  - [ ] learning rate - experiment?
    - [ ] scheduling
  - [x] wtf does the batch size do and what should it be (8 right now)
  - [ ] how many epochs to use?
- [ ] Experimenting - follow the schema to test model improvements
  - [ ] !!! set up experiment log (cool and robust) w/ 3 seeds etc. (see lab 6)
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
  - [x] plot loss curve
  - [ ] ...
  - [x] how do we evaluate on the val set?? there are no masks included?
  - [ ] we need to get the angles and shit from the final prediction
- [ ] Organizational
  - [ ] sort into source folder/scripts 
  - [x] make training script instead of jnb
  - [ ] jnb for evaluation/result plotting



### for the report/notes on what we're doing
- [ ] introduction
  - [ ] problem explanation
  - [ ] muscle structure background and example on ultrasound image
- [ ] literature
- [ ] methods
  - [ ] what is a unet and why is it cool
  - [ ] loss function
    - [ ] class imbalance
    - [ ]  multitask loss

