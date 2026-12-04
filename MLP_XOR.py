W1, W2 = 1, 1
BIAS = -0.5

def step(z):
    return 1 if z > 0 else 0

# Hidden layer
def perceptron(x1, x2):
    h1 = step(x1 - x2 + 0.5)
    h2 = step(-x1 + x2 + 0.5)

    # Output layer
    y = step(h1 + h2 - 1.5)

    return y

def main():
    print("x1 x2 | XOR Output")

    for x1 in (0, 1):
        for x2 in (0, 1):
            print(f" {x1}  {x2}  | {perceptron(x1, x2)}")

if __name__ == "__main__":
    main()