import random
import matplotlib.pyplot as plt

class Menace:
    def __init__(self):
        self.matchboxes = {}
        self.wins = 0
        self.draws = 0
        self.losses = 0

    # Initialize matchbox if unseen
    def get_beads(self, state):
        if state not in self.matchboxes:
            moves = [i for i, x in enumerate(state) if x == 0]
            self.matchboxes[state] = {m: 10 for m in moves}
        return self.matchboxes[state]

    # Choose move using bead-weighted sampling
    def choose_move(self, state):
        beads = self.get_beads(state)
        total = sum(beads.values())

        if total == 0:
            moves = [i for i, x in enumerate(state) if x == 0]
            return random.choice(moves) if moves else None

        r = random.randint(1, total)
        cumulative = 0
        for move, count in beads.items():
            cumulative += count
            if r <= cumulative:
                return move

    # Check winner
    def check_winner(self, state):
        winning_lines = [
            (0,1,2),(3,4,5),(6,7,8),
            (0,3,6),(1,4,7),(2,5,8),
            (0,4,8),(2,4,6)
        ]
        for a,b,c in winning_lines:
            if state[a] == state[b] == state[c] and state[a] != 0:
                return state[a]
        if 0 not in state:
            return "Draw"
        return None

    # Training loop
    def train(self, episodes=3000):
        history = []

        for episode in range(episodes):
            game_history = []
            state = (0,)*9

            for turn in range(9):
                empty = [i for i, x in enumerate(state) if x == 0]
                if not empty:
                    break

                if turn % 2 == 0:    # MENACE
                    move = self.choose_move(state)
                else:                # Random opponent
                    move = random.choice(empty)

                # Save MENACE’s moves only
                if turn % 2 == 0:
                    game_history.append((state, move))

                # Apply the move
                board = list(state)
                board[move] = 1 if turn % 2 == 0 else 2
                state = tuple(board)

                winner = self.check_winner(state)
                if winner is not None:
                    break

            # Assign reinforcement
            if winner == 1:
                reward = 3
                self.wins += 1
            elif winner == 2:
                reward = -1
                self.losses += 1
            else:
                reward = 1
                self.draws += 1

            # Update bead counts for states MENACE visited
            for s, m in game_history:
                beads = self.matchboxes[s]
                beads[m] = max(1, beads[m] + reward)

            # Track running win rate
            total_games = self.wins + self.draws + self.losses
            history.append(self.wins / total_games)

        return history


# Run the MENACE system
menace = Menace()
win_rates = menace.train(3000)

print(f"Final Stats:")
print(f"Wins:   {menace.wins}")
print(f"Draws:  {menace.draws}")
print(f"Losses: {menace.losses}")

# Plot results
plt.plot(win_rates)
plt.title("MENACE Learning Curve (Win Rate vs Random)")
plt.xlabel("Episode")
plt.ylabel("Win Rate")
plt.grid()
plt.savefig("menace_results.png")
plt.show()
