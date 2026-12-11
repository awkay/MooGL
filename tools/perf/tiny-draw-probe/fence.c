/*
 * fence.c: apply the library's own MSL fences to SPIRV-Cross output, as
 * spirvToMetal does (mglFenceMsl, then mglFenceTexWrap), and print the result.
 * Links libmoogl; used by regen.sh.
 */
#include <stdio.h>
#include <stdlib.h>

char *mglFenceMsl(const char *head, const char *msl);
char *mglFenceTexWrap(const char *msl);

int main(int argc, char **argv)
{
    static const char pragma[] = "#pragma clang diagnostic ignored \"-Wmtl-shader-return-type\"\n";
    FILE *f;
    long n;
    char *src, *a, *b;

    if (argc != 2 || !(f = fopen(argv[1], "rb")))
    {
        fprintf(stderr, "fence <spirv-cross-output.metal>\n");
        return 2;
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    src = malloc((size_t)n + 1);
    if (fread(src, 1, (size_t)n, f) != (size_t)n)
        return 1;
    src[n] = 0;
    fclose(f);
    if (!(a = mglFenceMsl(pragma, src)) || !(b = mglFenceTexWrap(a)))
        return 1;
    fputs(b, stdout);
    return 0;
}
