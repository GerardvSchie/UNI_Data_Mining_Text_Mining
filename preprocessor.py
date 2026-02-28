from nltk.tokenize import word_tokenize
import nltk
import os
import sklearn.feature_selection
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer


class Preprocessor:
    REMOVE_CHARACTERS = ',.\'\"`()[]!?*'

    @staticmethod
    def process(text: str) -> [str]:
        text = text.lower()
        tokens = Preprocessor.tokenize(text)
        tokens = Preprocessor.lemmatize(tokens)
        tokens = Preprocessor.remove_stopwords(tokens)

        return tokens

    @staticmethod
    def tokenize(text: str) -> [str]:
        tokens = word_tokenize(text)
        result_tokens = []

        for token in tokens:
            if all([Preprocessor.REMOVE_CHARACTERS.__contains__(character) for character in token]):
                length = len(token)
                if length > 1 and token == '.' * length:
                    result_tokens.append('...')

                continue

            result_tokens.append(token)

        return result_tokens

    @staticmethod
    def lemmatize(tokens: [str]) -> [str]:
        word_net_lemmatizer = nltk.wordnet.WordNetLemmatizer()
        pos_tagger = nltk.pos_tag(tokens)

        lemmatized_tokens = []
        for word, tag in pos_tagger:
            lemmatized_tokens.append(word_net_lemmatizer.lemmatize(word, pos=Preprocessor.wordnet_pos(tag)))

        return lemmatized_tokens

    @staticmethod
    def wordnet_pos(tag: str) -> str:
        if len(tag) == 0:
            return nltk.corpus.wordnet.NOUN

        first_char = tag[:1]
        if first_char == 'J':
            return nltk.corpus.wordnet.ADJ
        elif first_char == 'V':
            return nltk.corpus.wordnet.VERB
        elif first_char == 'N':
            return nltk.corpus.wordnet.NOUN
        elif first_char == 'R':
            return nltk.corpus.wordnet.ADV
        else:
            return nltk.corpus.wordnet.NOUN

    @staticmethod
    def remove_stopwords(tokens: [str]) -> [str]:
        english_stopwords = nltk.corpus.stopwords.words('english')
        return [token for token in tokens if token not in english_stopwords]

    @staticmethod
    def tf_idf_stuff(lines: [str]):
        vectorizer = CountVectorizer()
        analyze = vectorizer.build_analyzer()

        for line in lines:
            analyze(line)

        X = vectorizer.fit_transform(lines)
        print('Vectorized:\n', X)
        feature_names = vectorizer.get_feature_names_out()
        print('Word list:', feature_names)

        transformer = TfidfTransformer()
        transformer.fit_transform(X)
        print('transformed', transformer.idf_)


if __name__ == '__main__':
    nltk.download('stopwords')
    nltk.download('omw-1.4')
    nltk.download('averaged_perceptron_tagger')

    for root, dirs, files in os.walk("data"):
        for file in files:
            if not file.endswith(".txt"):
                continue

            path = os.path.join(root, file)

            with open(path, encoding="utf-8") as f:
                line = f.readline()

            new_path = path.replace('data', 'preprocessed_data')
            tokens = Preprocessor.process(line)
            new_line = str.join(' ', tokens)

            os.makedirs(os.path.split(new_path)[0], exist_ok=True)
            with open(new_path, mode='w') as f:
                f.write(new_line)
