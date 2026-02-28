from sklearn.metrics import confusion_matrix


class Results:
    def __init__(self, true_classes: [bool], predicted_classes: [bool], method: str, bigram: bool):
        self.method = method
        self.is_bigram = bigram
        self.confusion_matrix = confusion_matrix(true_classes, predicted_classes).ravel()
        tn, fp, fn, tp = self.confusion_matrix
        self.accuracy = (tn + tp) / sum([tn, fp, fn, tp])
        print('RUN ACCURACY:', self.accuracy)

    def __str__(self):
        lines = [f'---- Results {self.method}: bigram = {self.is_bigram} -----']

        tn, fp, fn, tp = self.confusion_matrix

        lines.append(f'{(tn, fp)}           :: tn, fp')
        lines.append(f'{(fn, tp)}           :: fn, tp')
        lines.append(f'{(tn + tp) / sum([tn, fp, fn, tp])}         accuracy')

        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * (precision * recall) / (precision + recall)

        lines.append(f'{precision}         Precision')
        lines.append(f'{recall}         Recall')
        lines.append(f'{f1}         F1-Score')
        return "\n".join(lines)
