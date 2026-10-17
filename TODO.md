## DLVR TODO list
this is a list to remember and coordinate - put a note if ur working on something and if/how it is done

- [ ] Sanity checks
  - [ ] image duplication
  - [ ] ...
- [ ] Training
  - [x] get cuda to work
    - [ ] are we transferring everything to GPU? (model yes, but all tensors?)
  - [ ] is the loop supposed to train so slow?
  - [ ] memory optimization
  - [ ] loss function
    - [ ] does it work as intended?
      - [ ] problem: validation loss always lower than train loss, that can't be right
  - [x] get training loop to work - baseline!!!!!!!
  - [ ] weight initialization - how to do it, should we experiment?
  - [x] batch normalization - is being done in UNet architecture, but should we experiment?
  - [ ] normalization - when, why, implement
  - [ ] learning rate - experiment?
  - [ ] wtf does the batch size do and what should it be (8 right now)
  - [ ] how many epochs to use?
- [ ] Experimenting - follow the schema to test model improvements
  - [ ] data augmentation
  - [ ] training params
  - [ ] attention
  - [ ] dense connections
  - [ ] regularization
    - [ ] dropout
    - [ ] early stopping
    - [ ] ...
- [ ] Model Performance
  - [x] plot loss curve
  - [ ] ...
  - [ ] how do we evaluate on the val set?? there are no masks included?
  - [ ] we need to get the angles and shit from the final prediction
- [ ] Organizational
  - [ ] sort into source folder/scripts 
  - [ ] make training script instead of jnb
  - [ ] jnb for evaluation/result plotting



### for the report/notes on what we're doing
- [ ] introduction
  - [ ] problem explanation
- [ ] literature
- [ ] methods
  - [ ] 
