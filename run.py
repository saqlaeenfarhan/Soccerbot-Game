"""Launch the Robo Soccer 3D Simulator."""

from soccerbot.app import RoboSoccerApp


def main() -> None:
    app = RoboSoccerApp()
    app.run()


if __name__ == "__main__":
    main()
