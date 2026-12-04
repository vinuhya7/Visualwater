W1, W2 = 1, 1
BIAS = -1.5

def step(z):
    return 1 if z > 0 else 0

def perceptron(x1, x2):
    z = W1 * x1 + W2 * x2 + BIAS
    return step(z)

def main():
    print("x1 x2 | z    | AND Output")

    for x1 in (0, 1):
        for x2 in (0, 1):
            z = W1 * x1 + W2 * x2 + BIAS
            print(f" {x1}  {x2}  | {z:4.1f} | {perceptron(x1, x2)}")

if __name__ == "__main__":
    main()