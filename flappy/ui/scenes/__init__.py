from .menu import MenuScene
from .play import PlayScene
from .settings import SettingsScene
from .train import TrainScene
from .versus import VersusScene
from .watch import WatchScene

SCENES = {
    "menu": MenuScene,
    "play": PlayScene,
    "watch": WatchScene,
    "train": TrainScene,
    "versus": VersusScene,
    "settings": SettingsScene,
}
