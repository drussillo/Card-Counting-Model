from final import data, model
import numpy as np
import random, cv2
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


get_rank = {
        "a" : 11,
        "2" : 2,
        "3" : 3, 
        "4" : 4,
        "5" : 5,
        "6" : 6,
        "7" : 7,
        "8" : 8,
        "9" : 9,
        "10" : 10,
        "j" : 12,
        "q" : 13,
        "k" : 14
        }


def get_counting_error_rate(y_test, predictions):
    errors = 0
    for label, prediction in zip(y_test, predictions):
        label_val = get_rank[label]
        prediction_val = get_rank[prediction]
        if is_counting_error(label_val, prediction_val):
            errors += 1
    return errors / len(predictions) * 100

def get_tag_value(rank):
    if 2 <= rank <= 6: return 1
    if 7 <= rank <= 9: return 0
    if 10 <= rank <= 14: return -1

def is_counting_error(label_val, prediction_val):
    return ((2 <= label_val <= 6 and not 2 <= prediction_val <= 6) or
            (7 <= label_val <= 9 and not 7 <= prediction_val <= 9) or
            (10 <= label_val <= 14 and not 10 <= prediction_val <= 14))

def prepare_shoe(decks=6):
    new_shoe = []

    for deck in range(decks):
        new_shoe.extend(["a", "2", "3", "4", "5", "6", "7", "8", "9", "10", "j","q", "k"] * 4)
    random.shuffle(new_shoe)

    return new_shoe

def draw_card(shoe, y, test=False):
    label = shoe.pop()
    indices_of_label = np.where(np.array(y) == label)[0]
    card_index = random.choice(indices_of_label)
    return (get_rank[label], card_index)
    

def simulate(starting_bet=10, decks=6, test=False):
    X, y, paths = data.get_features("data/test" if test else "data/valid")
    clf = model.load_stacked_model()
    prepare_shoe(decks)

    shoe = prepare_shoe()
    running_count = 0
    remaining_decks = decks
    bet_multiplier = 1

    
    def draw_next(event):
        nonlocal shoe, running_count, remaining_decks, bet_multiplier

        if not image.get_visible():
            image.set_visible(True)
            title.set_visible(True)

        if remaining_decks < 0.5:
            shoe = prepare_shoe()
            running_count = 0
            remaining_decks = decks
            bet_multiplier = 1

        rank, card_index = draw_card(shoe, y, test)
        card_image = cv2.imread(paths[card_index])
        image.set_data(card_image)
        fig.canvas.draw_idle()
        prediction = clf.predict((X[card_index],))

        predicted_tag = get_tag_value(get_rank[prediction[0]])
        label_tag = get_tag_value(rank)
        running_count += predicted_tag
        remaining_decks -= 1/52
        true_count = running_count / remaining_decks

        if round(true_count) <= -4: bet_multiplier = 0
        elif round(true_count) <= -3: bet_multiplier = 0.25
        elif round(true_count) <= -2: bet_multiplier = 0.5
        elif round(true_count) <= -1: bet_multiplier = 0.75
        elif round(true_count) <= 0: bet_multiplier = 1
        elif round(true_count) <= 1: bet_multiplier = 2
        elif round(true_count) <= 2: bet_multiplier = 3
        elif round(true_count) <= 3: bet_multiplier = 5
        elif round(true_count) <= 4: bet_multiplier = 7
        else: bet_multiplier = 10


        predicted_rank_text.set_text(f"Predicted Rank: {prediction[0]}")
        predicted_tag_text.set_text(f"Predicted Tag: {predicted_tag}")
        predicted_tag_text.set_color("#000000" if predicted_tag == label_tag else "#FF3333")
        running_count_text.set_text(f"Running Count: {running_count}")
        true_count_text.set_text(f"True Count: {true_count:.2f}")
        bet_text.set_text(f"Bet: {round(starting_bet * bet_multiplier)} (Multiplier: {bet_multiplier})")
        remaining_decks_text.set_text(f"Remaining Decks: {remaining_decks:.1f}")


    fig, ax = plt.subplots(figsize=(8, 10))
    plt.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.30)
    ax.axis("off")
    image = ax.imshow([[0]], visible=False)
    title = ax.set_title("Drawn Card", fontsize=16, visible=False)

    predicted_rank_text = fig.text(0.08, 0.23, "Predicted Rank: --", fontsize=12)
    predicted_tag_text = fig.text(0.08, 0.17, "Predicted Tag: --", fontsize=12)
    running_count_text = fig.text(0.55, 0.23, "Running Count: --", fontsize=12)
    true_count_text = fig.text(0.55, 0.17, "True Count: --", fontsize=12)
    bet_text = fig.text(0.08, 0.11, "Bet: -- (Multiplier: --)", fontsize=12)
    remaining_decks_text = fig.text(0.55, 0.11, "Remaining Decks: --", fontsize=12)
    
    ax_next = plt.axes([0.30, 0.025, 0.15, 0.06])
    ax_exit = plt.axes([0.55, 0.025, 0.15, 0.06])
    btn_exit = Button(ax_exit, "Exit")
    btn_exit.on_clicked(lambda event: plt.close(fig))
    btn_next = Button(ax_next, "Draw")
    btn_next.on_clicked(draw_next)

    plt.show()


