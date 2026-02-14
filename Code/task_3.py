from datasets import load_dataset
from sklearn_crfsuite import CRF
from sklearn_crfsuite.metrics import flat_classification_report
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import copy
import random


ID2TAG = {
    0: "O",
    1: "B-PER",
    2: "I-PER",
    3: "B-ORG",
    4: "I-ORG",
    5: "B-LOC",
    6: "I-LOC",
    7: "B-MISC",
    8: "I-MISC",
}


def load_conll():
    dataset = load_dataset("conll2003", trust_remote_code=True)
    return dataset["train"], dataset["validation"], dataset["test"]


def word2features(sent, i, drop=None):
    if drop is None:
        drop = set()

    word = sent[i]["word"]
    features = {}
    ## Lexical features 
    if "lexical" not in drop:
        ## Basic word features
        features["word.lower()"] = word.lower()

        if i > 0:
            prev = sent[i - 1]["word"]  # Previous word
            features["-1:word.lower()"] = prev.lower() # prev word in lowercase
            features["-1:word.istitle()"] = prev.istitle() # if the previous word is title-cased

        if i < len(sent) - 1:
            nxt = sent[i + 1]["word"]
            features["+1:word.lower()"] = nxt.lower()# next word in lowercase
            features["+1:word.istitle()"] = nxt.istitle() # if the next word is titlecased

        if i > 1:
            features["-2:word.lower()"] = sent[i - 2]["word"].lower() # word two positions back in lowercase
        if i < len(sent) - 2:
            features["+2:word.lower()"] = sent[i + 2]["word"].lower() #Word two positions forward in lowercase

    if "sub_word" not in drop: # sub-word features last 2-3 characters and first 2-3 characters
        features["word[-3:]"] = word[-3:]
        features["word[-2:]"] = word[-2:]
        features["word[:2]"] = word[:2]
        features["word[:3]"] = word[:3]

    if "shape" not in drop: # word shape features like isupper, istitle, isdigit, isalpha, all_caps, proper_case
        features["word.isupper()"] = word.isupper()
        features["word.istitle()"] = word.istitle()
        features["word.isdigit()"] = word.isdigit()
        features["word.isalpha()"] = word.isalpha()

        if word.isupper(): # if the word is all uppercase, we can add a feature to indicate that
            features["word.all_caps"] = True
        elif len(word) > 1 and word[0].isupper() and word[1:].islower():
            features["word.proper_case"] = True

    if "pattern" not in drop: # pattern features like if the word contains hyphen, digit, dot
        features["word.has_hyphen"] = "-" in word
        features["word.has_digit"] = any(c.isdigit() for c in word)
        features["word.has_dot"] = "." in word

    if "structural" not in drop: # structural features like if the word is at the beginning or end of the sentence, and the length of the word
        features["bias"] = 1.0
        features["word.length"] = len(word)

        if i == 0:
            features["BOS"] = True
        if i == len(sent) - 1:
            features["EOS"] = True

    return features


def sent2features(sentence, drop=None):
    return [word2features(sentence, i, drop) for i in range(len(sentence))]


def sent2labels(sentence):
    return [ID2TAG[token["ner_tags"]] for token in sentence]


def prepare_data(dataset_split, drop=None):
    X, y = [], []

    for example in dataset_split:
        tokens = example["tokens"]
        tags = example["ner_tags"]
        sentence = [{"word": w, "ner_tags": t} for w, t in zip(tokens, tags)]

        X.append(sent2features(sentence, drop))
        y.append(sent2labels(sentence))

    return X, y


def flatten(l):
    return [item for sublist in l for item in sublist]


def train_crf(X_train, y_train):
    crf = CRF(
        algorithm="lbfgs",
        max_iterations=100,
        all_possible_transitions=True,
        c1=0.1,
        c2=0.1,
    )
    crf.fit(X_train, y_train)
    return crf


def evaluate(crf, X_test, y_test, verbose=False):
    y_pred = crf.predict(X_test)

    y_true_flat = flatten(y_test)
    y_pred_flat = flatten(y_pred)

    acc = accuracy_score(y_true_flat, y_pred_flat)
    macro_f1 = f1_score(y_true_flat, y_pred_flat, average="macro")

    if verbose:
        print(flat_classification_report(y_test, y_pred))
        print(f"Token Accuracy: {acc:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

    return acc, macro_f1


def run_group_ablation(train_data, test_data):
    print("\n=== Feature Group Ablation ===")

    X_train, y_train = prepare_data(train_data)
    X_test, y_test = prepare_data(test_data)

    baseline_model = train_crf(X_train, y_train)
    _, base_f1 = evaluate(baseline_model, X_test, y_test)

    print(f"\nBaseline Macro F1: {base_f1:.4f}")

    feature_groups = ["lexical", "sub_word", "shape", "pattern", "structural"]

    for group in feature_groups:
        X_train_g, y_train_g = prepare_data(train_data, drop={group})
        X_test_g, y_test_g = prepare_data(test_data, drop={group})

        model = train_crf(X_train_g, y_train_g)
        _, f1 = evaluate(model, X_test_g, y_test_g)

        drop_score = base_f1 - f1
        print(f"{group:15s} F1 Drop: {drop_score:.4f}")


def permutation_ablation_test(train_data, test_data, num_shuffles=5):
    print("\n=== Permutation Feature Importance (Per Feature) ===")

    X_train, y_train = prepare_data(train_data)
    X_test, y_test = prepare_data(test_data)

    model = train_crf(X_train, y_train)
    _, base_f1 = evaluate(model, X_test, y_test)

    print(f"Baseline Test Macro F1: {base_f1:.4f}\n")

    feature_set = set()
    for sent in X_test:
        for token in sent:
            feature_set.update(token.keys())

    feature_list = sorted(feature_set)
    results = []

    for feat in feature_list:
        drops = []

        for _ in range(num_shuffles):
            X_perm = copy.deepcopy(X_test)

            values = []
            positions = []

            for i, sent in enumerate(X_perm):
                for j, token in enumerate(sent):
                    if feat in token:
                        values.append(token[feat])
                        positions.append((i, j))

            if not values:
                continue

            random.shuffle(values)

            for (i, j), val in zip(positions, values):
                X_perm[i][j][feat] = val

            _, f1 = evaluate(model, X_perm, y_test)
            drops.append(base_f1 - f1)

        if drops:
            avg_drop = sum(drops) / len(drops)
            results.append((feat, avg_drop))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\nPermutation Feature Importance (Per Feature)")
    print("-" * 60)
    print(f"{'Feature':30s} {'Avg F1 Drop'}")
    print("-" * 60)
    for feat, drop_val in results:
        print(f"{feat:30s} {drop_val:.4f}")


def main():
    train_data, val_data, test_data = load_conll()

    ## Run group ablation test
    run_group_ablation(train_data, test_data)
    ## Run permutation ablation test
    permutation_ablation_test(train_data, test_data, num_shuffles=5)


if __name__ == "__main__":
    main()
