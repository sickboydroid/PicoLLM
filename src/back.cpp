#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace std;

#define all(x) (x).begin(), (x).end()



int to_idx(char c) {
  if (c == ' ')
    return 26;
  return c - 'a';
}

const int N = 4;
map<array<int, N>, array<int, 27>> freq;
map<array<int, N>, array<double, 27>> probs;

bool train(const string& path) {
  ifstream stream(path);
  if (!stream) { cerr << "Could not open " << path << '\n'; return false; }
  string content((istreambuf_iterator<char>(stream)), istreambuf_iterator<char>());

  int64_t seen = 0;
  array<int, N> prev;
  for (int i = 0; i < N; i++)
    prev[i] = to_idx('a');

  for (char& c : content) {
    seen++;
    if (seen % 1000000 == 0)
      cout << (double)seen * 100 / content.size() << endl;
    c = static_cast<char>(tolower(static_cast<unsigned char>(c)));
    if (('a' <= c && c <= 'z') || c == ' ') {
      int cur = to_idx(c);
      freq[prev][cur]++;
      for (int i = 1; i < N; i++)
        prev[i - 1] = prev[i];
      prev[N - 1] = cur;
    }
  }
  return !freq.empty();
}

void normalize() {
  for (const auto& [prev_state, counts] : freq) {
    int64_t tot = accumulate(counts.begin(), counts.end(), 0ll);
    if (tot == 0)
      continue;

    for (int c = 0; c < 27; c++) {
      probs[prev_state][c] = (double)counts[c] / tot;
    }
  }
}

char to_char(int idx) {
  if (idx == 26)
    return ' ';
  return idx + 'a';
}

void predict(array<int, N>& prev) {
  random_device rd;
  mt19937 rng(rd());
  string gen;
  for (int i = 0; i < N; i++) {
    gen.push_back(to_char(prev[i]));
  }

  for (int i = 0; i < 1000; i++) {
    vector<double> curProbs(27);
    double sum = 0;
    for (int j = 0; j < 27; j++) {
      curProbs[j] = probs[prev][j];
      sum += curProbs[j];
    }

    if (sum == 0) {
      cout << "No enough data to predict" << endl;
      break;
    }

    discrete_distribution<int> dist(all(curProbs));
    int next = dist(rng);
    gen.push_back(to_char(next));
    for (int k = 1; k < N; k++)
      swap(prev[k], prev[k - 1]);
    prev[N - 1] = next;
  }
  cout << gen << endl;
}
int main(int argc, char** argv) {
  if (argc != 2) {
    cerr << "Usage: " << argv[0] << " <training-text>\n";
    return 1;
  }
  cout << "Training..." << endl;
  if (!train(argv[1])) return 1;

  cout << "Normalizing..." << endl;
  normalize();
  while (true) {
    string inp;
    cout << "Enter N = " << N << " chars: ";
    if (!getline(cin, inp) || inp == "exit") break;
    if (inp.size() != N || inp.find_first_not_of("abcdefghijklmnopqrstuvwxyz ") != string::npos) {
      cout << "Input Not Valid" << endl;
      continue;
    }
    cout << "Predicting..." << endl;
    array<int, N> parsed;
    for (int i = 0; i < N; i++) {
      parsed[i] = to_idx(inp[i]);
    }
    predict(parsed);
  }
  return 0;
}

/*
Case 1:
starts and ends betwee

-----a--c---d-b----
*/
