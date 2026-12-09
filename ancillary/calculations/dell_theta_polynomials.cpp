// Exact truncated products of Fourier theta series for the rank-three certificate.
// Python checks the exponent-encoding and integer-accumulation bounds first.
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Exponent = std::int64_t;
using Polynomial = std::unordered_map<Exponent, __int128>;
using Series = std::vector<Polynomial>;

static void add(Series& left, const Series& right) {
    for (std::size_t d = 0; d < left.size(); ++d) {
        for (const auto& [power, coefficient] : right[d]) {
            auto& out = left[d][power];
            out += coefficient;
            if (out == 0) left[d].erase(power);
        }
    }
}

static Series multiply_theta(const Series& input, Exponent shift, int order) {
    Series out(order + 1);
    for (int d = 0; d <= order; ++d) {
        auto& target = out[d];
        target.reserve(2 * input[d].size() + 20);
        for (int n = -order-1; n <= order+2; ++n) {
            const int w = n*(n-1)/2;
            if (w > d) continue;
            const int sign = n%2 ? -1 : 1;
            for (const auto& [power, coefficient] : input[d-w])
                target[power+n*shift] += sign*coefficient;
        }
        for (auto it = target.begin(); it != target.end(); ) {
            if (it->second == 0) it = target.erase(it);
            else ++it;
        }
    }
    return out;
}

int main() {
    std::string name, op;
    int order, length;
    while (std::cin >> name >> order >> length) {
        std::vector<Series> stack;
        for (int i = 0; i < length; ++i) {
            Exponent value;
            if (!(std::cin >> op >> value)) return 2;
            if (op == "const") {
                stack.emplace_back(order+1);
                stack.back()[0][0] = value;
            } else if (op == "mul" && !stack.empty()) {
                stack.back() = multiply_theta(stack.back(), value, order);
            } else if (op == "add" && stack.size() >= 2) {
                auto right = std::move(stack.back());
                stack.pop_back();
                add(stack.back(), right);
            } else return 2;
        }
        if (stack.size() != 1) return 2;
        for (const auto& polynomial : stack.front())
            for (const auto& [power, coefficient] : polynomial)
                if (coefficient != 0) {
                    std::cerr << "Nonzero coefficient at " << name << ", exponent " << power << '\n';
                    return 1;
                }
        std::cout << name << '\n';
    }
}
