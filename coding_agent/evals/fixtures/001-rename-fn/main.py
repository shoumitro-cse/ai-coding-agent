"""Entry point — used by eval task 001-rename-fn."""
from calc import add, sub


def main():
    print(add(2, 3))
    print(sub(10, 4))


if __name__ == "__main__":
    main()
