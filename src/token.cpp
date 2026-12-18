#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

#define all(x) (x).begin(), (x).end()



// N is the context size (e.g., N=2 means it looks at the previous 2 words to predict the next)
const int N = 2;

// Vocabulary mappings
unordered_map<string, int> word2id;
vector<string> id2word;

// State tracking:
// map< Context, unordered_map< NextWordID, Count/Prob > >
map<array<int, N>, unordered_map<int, int>> freq;
map<array<int, N>, unordered_map<int, double>> probs;

// Utility to clean words (lowercase, strip non-alphabet chars)
string clean_word(const string& w) {
  string res;
  for (unsigned char c : w) {
    if (isalpha(c))
      res += static_cast<char>(tolower(c));
  }
  return res;
}

// Convert a word to its unique integer ID, expanding the vocab if it's new
int get_id(const string& w) {
  auto it = word2id.find(w);
  if (it == word2id.end()) {
    int new_id = id2word.size();
    word2id[w] = new_id;
    id2word.push_back(w);
    return new_id;
  }
  return it->second;
}

bool train(const string& path) {
  ifstream stream(path);
  if (!stream.is_open()) {
    cerr << "Could not open file " << path << endl;
    return false;
  }

  string raw_word;
  array<int, N> prev;
  int words_read = 0;
  int64_t seen = 0;

  cout << "Reading and tokenizing..." << endl;

  while (stream >> raw_word) {
    string word = clean_word(raw_word);
    if (word.empty())
      continue;

    seen++;
    if (seen % 1000000 == 0)
      cout << "Processed " << seen << " words..." << endl;

    int cur = get_id(word);

    // Fill the initial buffer of N words first
    if (words_read < N) {
      prev[words_read] = cur;
      words_read++;
      continue;
    }

    // Record the transition
    freq[prev][cur]++;

    // Slide the window forward
    for (int i = 1; i < N; i++) {
      prev[i - 1] = prev[i];
    }
    prev[N - 1] = cur;
  }
  cout << "Total unique words (vocab size): " << id2word.size() << endl;
  return !freq.empty();
}

void normalize() {
  for (const auto& [prev_state, counts] : freq) {
    int64_t tot = 0;
    for (const auto& [next_word, count] : counts) {
      tot += count;
    }

    if (tot == 0)
      continue;

    for (const auto& [next_word, count] : counts) {
      probs[prev_state][next_word] = (double)count / tot;
    }
  }
}

void predict(array<int, N>& prev, int generate_count = 50) {
  random_device rd;
  mt19937 rng(rd());

  // Print the prompt words
  for (int i = 0; i < N; i++) {
    cout << id2word[prev[i]] << " ";
  }

  for (int i = 0; i < generate_count; i++) {
    // Check if we have seen this context before
    if (probs.find(prev) == probs.end()) {
      cout << "\n[Not enough data to predict further]" << endl;
      break;
    }

    const auto& next_word_probs = probs[prev];

    vector<double> curProbs;
    vector<int> curIds;

    // Extract parallel arrays of probabilities and word IDs
    for (const auto& [id, prob] : next_word_probs) {
      curIds.push_back(id);
      curProbs.push_back(prob);
    }

    // Sample the next word based on the probability distribution
    discrete_distribution<int> dist(all(curProbs));
    int next_idx = dist(rng);
    int next_word_id = curIds[next_idx];

    cout << id2word[next_word_id] << " ";

    // Slide the window for the next iteration
    for (int k = 1; k < N; k++) {
      prev[k - 1] = prev[k];
    }
    prev[N - 1] = next_word_id;
  }
  cout << endl;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    cerr << "Usage: " << argv[0] << " <training-text>\n";
    return 1;
  }
  cout << "Training..." << endl;
  if (!train(argv[1])) {
    cerr << "Training text must contain more than " << N << " words.\n";
    return 1;
  }
  cout << "Normalizing..." << endl;
  normalize();

  string line;
  while (cout << "\nEnter " << N << " seed words (or exit): " && getline(cin, line)) {
    if (line == "exit") break;
    istringstream input(line);
    array<int, N> parsed{};
    bool valid = true;
    for (int i = 0; i < N; i++) {
      string word;
      if (!(input >> word)) { valid = false; break; }
      const auto found = word2id.find(clean_word(word));
      if (found == word2id.end()) { valid = false; break; }
      parsed[i] = found->second;
    }
    string extra;
    if (!valid || input >> extra) {
      cout << "Enter exactly " << N << " known words.\n";
      continue;
    }
    predict(parsed, 100);
  }
  return 0;
}
