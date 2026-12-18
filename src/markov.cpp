#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;



int N;
uint64_t MOD_FACTOR;

unordered_map<uint64_t, array<uint32_t, 27>> freq;

inline int to_idx(char c) {
  return (c == ' ') ? 26 : (c - 'a');
}

inline char to_char(int idx) {
  return (idx == 26) ? ' ' : (idx + 'a');
}

bool train(const string& path) {
  FILE* file = fopen(path.c_str(), "rb");
  if (!file) {
    cerr << "Failed to open " << path << endl;
    return false;
  }

  // Get total file size for progress tracking
  fseek(file, 0, SEEK_END);
  uint64_t total_bytes = ftell(file);
  fseek(file, 0, SEEK_SET);

  // Pre-allocate map buckets to prevent slow rehashing during training
  freq.reserve(static_cast<size_t>(min<uint64_t>(total_bytes, 5000000)));

  const size_t BUF_SIZE = 1024 * 1024;  // 1 MB chunk buffer
  vector<char> buffer(BUF_SIZE);

  uint64_t state = 0;
  uint64_t processed_bytes = 0;
  size_t bytes_read;
  char prevC = ' ';

  while ((bytes_read = fread(buffer.data(), 1, BUF_SIZE, file)) > 0) {
    for (size_t i = 0; i < bytes_read; i++) {
      char c = buffer[i];

      // Fast tolower
      if (c >= 'A' && c <= 'Z')
        c += 32;

      if ((c >= 'a' && c <= 'z') || (c == ' ' && prevC != ' ')) {
        int cur = to_idx(c);

        // O(1) hash map update
        freq[state][cur]++;

        // Shift state: drop oldest char (modulo), add newest char
        state = (state % MOD_FACTOR) * 27 + cur;
        prevC = c;
      }
    }

    processed_bytes += bytes_read;

    // Print dynamic progress
    double mb_processed = (double)processed_bytes / (1024 * 1024);
    double mb_total = (double)total_bytes / (1024 * 1024);
    double percentage = total_bytes ? (mb_processed / mb_total) * 100.0 : 0;

    printf("\rProcessing: %.2f MB / %.2f MB (%.2f%%)", mb_processed, mb_total, percentage);
    fflush(stdout);
  }

  printf("\nTraining complete! Unique states recorded: %zu\n", freq.size());
  bool ok = !ferror(file) && !freq.empty();
  fclose(file);
  return ok;
}

void predict(uint64_t state, mt19937& rng) {
  string gen;

  // Decode the initial state integer back to N characters
  uint64_t temp = state;
  for (int i = 0; i < N; i++) {
    gen.push_back(to_char(temp % 27));
    temp /= 27;
  }
  reverse(gen.begin(), gen.end());

  for (int i = 0; i < 1000; i++) {
    // Check if we have seen this exact sequence before
    auto it = freq.find(state);
    if (it == freq.end()) {
      cout << "\n[Not enough data to predict further]" << endl;
      break;
    }

    // discrete_distribution natively handles raw frequencies (no normalization needed)
    const auto& counts = it->second;
    discrete_distribution<int> dist(counts.begin(), counts.end());
    int next = dist(rng);

    gen.push_back(to_char(next));

    // Shift state forward
    state = (state % MOD_FACTOR) * 27 + next;
  }
  cout << gen << endl;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    cerr << "Usage: " << argv[0] << " <training-text>\n";
    return 1;
  }
  cout << "Enter value for N (max 13): ";
  if (!(cin >> N) || N < 1 || N > 13) {
    cerr << "Invalid N. Must be between 1 and 13." << endl;
    return 1;
  }

  // Dynamically calculate the modulo factor for discarding the oldest character
  // MOD_FACTOR = 27^(N-1)
  MOD_FACTOR = 1;
  for (int i = 0; i < N - 1; i++) {
    MOD_FACTOR *= 27;
  }

  if (!train(argv[1])) return 1;
  cin.ignore(numeric_limits<streamsize>::max(), '\n');

  random_device rd;
  mt19937 rng(rd());

  while (true) {
    string inp;
    cout << "\nEnter " << N << " seed chars (or type 'exit'): ";
    if (!getline(cin, inp)) break;

    if (inp == "exit")
      break;
    if (inp.size() != static_cast<size_t>(N)) {
      cout << "Error: You must enter exactly " << N << " characters." << endl;
      continue;
    }

    // Parse seed string into our uint64_t state representation
    uint64_t state = 0;
    for (int i = 0; i < N; i++) {
      char c = inp[i];
      if (c >= 'A' && c <= 'Z')
        c += 32;
      if (c != ' ' && (c < 'a' || c > 'z')) {
        state = UINT64_MAX;
        break;
      }
      state = state * 27 + to_idx(c);
    }

    if (state == UINT64_MAX) {
      cout << "Use ASCII letters or spaces.\n";
      continue;
    }
    cout << "Predicting...\n" << endl;
    predict(state, rng);
  }
  return 0;
}
