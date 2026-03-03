from bs4 import BeautifulSoup
import glob
import nltk
import math
from nltk.corpus import wordnet
from nltk import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from string import punctuation
from collections import Counter, defaultdict
import regex as re
stops = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


class SearchEngine:
    # constructor -- generate an input query and give to build_index
    def __init__(self):
        self.query = self.input_query()
        self.index = self.build_index(self.query)

    # input_query - ask the user for a search query
    def input_query(self):
        input_query = input("Enter your search terms: ")
        return input_query

    # def weighted_tokenizor(self, text):
    #     soup = BeautifulSoup(text, 'html.parser')
    #
    #     zone_tags = [
    #         'title',
    #         'h1',
    #         'h2',
    #         'h3'
    #     ]
    #     found_tokens = []
    #     for tag in zone_tags:
    #         elements = soup.find_all(tag)
    #         # print(elements)
    #         for element in elements:
    #             tokens = self.better_tokenizor(element.get_text())
    #             found_tokens.append(tokens)
    #             # for token in tokens:
    #             #     term_frequencies[token] += weight
    #             # print(tokens)
    #
    #     # print(found_tokens)
    #     return found_tokens
    def better_tokenizor(self, text):
        # Initialise BeautifulSoup
        soup = BeautifulSoup(text, 'html.parser')

        # Remove irrelevant tags
        for script in soup.find_all('script'):
            script.decompose()
        for style in soup.find_all('style'):
            style.decompose()

        # Remove HTML tags
        a_string = soup.get_text()
        new_string = a_string.encode().decode('unicode-escape')

        # Regex to keep only words - removes line breaks and tabs
        clean_text = re.sub(r"[^\w\s]|[\n\t]", " ", new_string)

        # Tokenize words and set them to lowercase
        word_list = word_tokenize(clean_text.lower())

        # Stem each word and store in tokens
        tokens = [stemmer.stem(t) for t in word_list]

        # Or use Lemmatization:
        # tokens = [lemmatizer.lemmatize(t) for t in word_list]

        # Choose whether to remove stop words or not:
        tokens = [t for t in tokens if t not in stops and len(t) > 1]

        return tokens

    def build_index(self, query):
        # zone_weight = {
        #     'title': 3,
        #     'h1': 2,
        #     'h2': 2,
        #     'h3': 1.5
        # }
        html_files = glob.glob('*.html')

        # Initialise inverted index
        vocab_dict = dict()
        doc_ids = dict()
        postings = defaultdict(list)

        # Iterate html files, tokenize, populate index
        for i, file in enumerate(html_files):
            try:
                page = open(file, "r", encoding="utf8")
                doc_ids[len(doc_ids)] = file
            except (Exception,):
                continue

            # weighted_tokens = self.weighted_tokenizer(page)

            # Tokenize, and initialise a vocab frequency dictionary
            page_tokens = self.better_tokenizor(page)
            vocab_frequency = defaultdict(int)

            # Increase the recorded frequency for a given token, add to vocab dictionary
            # if necessary
            for token in page_tokens:
                vocab_frequency[token] += 1
                if token not in vocab_dict:
                    vocab_dict[token] = len(vocab_dict)

            # Populate postings table
            for token, freq in vocab_frequency.items():
                vocab_id = vocab_dict[token]
                postings[vocab_id].append((i, freq))

            page.close()

        # Tokenize input query and set to lower case
        query_list = word_tokenize(query.lower())

        # If using PorterStemmer for page tokenization, then it is wise
        # to use PorterStemmer for the query to ensure matches
        tokens = [stemmer.stem(q) for q in query_list]

        # Likewise, the same applies for lemmatization
        # tokens = [lemmatizer.lemmatize(q) for q in query_list]

        # Eliminate stop words from a query
        tokens = [t for t in tokens if t not in stops and len(t) > 1]

        # Check the query terms exist in the vocabulary dictionary
        if tokens[0] not in vocab_dict or tokens[1] not in vocab_dict:
            return []

        # Find IDs of the tokens in the vocab_dict table
        vocab_id1 = vocab_dict[tokens[0]]
        vocab_id2 = vocab_dict[tokens[1]]

        # Find the equivalent information in the postings table ie document ID and frequency
        postings1 = postings[vocab_id1]
        postings2 = postings[vocab_id2]

        # Convert to a dictionary for better manipulation
        postings_dict1 = {doc_id: freq for doc_id, freq in postings1}
        postings_dict2 = {doc_id: freq for doc_id, freq in postings2}

        # Intersect the documents retrieved for the given queries
        docs = set(postings_dict1.keys()).intersection(set(postings_dict2.keys()))

        results = []

        # Calculate TF-IDF score for the documents retrieved by each query
        for doc in docs:
            tf_query_1 = 1 + math.log(postings_dict1.get(doc, 0))
            tf_query_2 = 1 + math.log(postings_dict2.get(doc, 0))

            idf_1 = math.log(len(html_files) / len(postings[vocab_id1]))
            idf_2 = math.log(len(html_files) / len(postings[vocab_id2]))

            tfidf_1 = tf_query_1 * idf_1
            tfidf_2 = tf_query_2 * idf_2

            total_tfidf = tfidf_1 + tfidf_2

            results.append((doc, total_tfidf))

        # Sort the results
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
        for doc_id, result in sorted_results:
            print(f"{doc_ids[doc_id]} {result}")

        return sorted_results

# Initialise the class
if __name__ == '__main__':
    search_engine = SearchEngine()      # instantiate SearchEngine object
