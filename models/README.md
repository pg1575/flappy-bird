# Models

`best.pt` is the trained agent that ships with the game (Watch AI, Human vs AI and the menu's live preview use it).

* Train your own: `python train.py --save models/my_model.pt`
* Train in the game: **TRAIN AI → SAVE** writes `models/ingame.pt`
* Every `.pt` file in this folder shows up in **Watch AI** (press **L** to switch models).

Checkpoints contain the network weights, the agent config and metadata (training steps, test scores).
