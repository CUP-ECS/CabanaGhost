/*
 * @file
 * @author Patrick Bridges <pbridges@unm.edu>
 *
 * @section DESCRIPTION
 * 2 dimensional game of life with cabana-provided arrays, interation, and
 * halo exchange primitives
 */

#ifndef DEBUG
#define DEBUG 0
#endif

// Include Statements

#include <Cabana_Core.hpp>
#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include <mpi.h>

// And now
#include "Solver.hpp"

#if DEBUG
#include <iostream>
#endif

// Include Statements
#include <getopt.h>
#include <iomanip>
#include <iostream>
#include <stdlib.h>

#include "ProblemManager.hpp"
using namespace Cabana::Grid;

// Short Args: n - Cell Count
// x - On-node Parallelism ( Serial/Threaded/OpenMP/CUDA ),
// t - Time Steps, F - Write Frequency
static char* shortargs = (char*)"n:t:x:F:c:p:wh";

static option longargs[] = {
    // Basic simulation parameters
    { "ncells", required_argument, NULL, 'n' },
    { "timesteps", required_argument, NULL, 't' },
    { "driver", required_argument, NULL, 'x' },
    { "write-freq", required_argument, NULL, 'F' },
    { "comm-space", required_argument, NULL, 'c' },
    { "print-freq", required_argument, NULL, 'p' },
    { "warmup", no_argument, NULL, 'w' },
    { "help", no_argument, NULL, 'j' },
    { 0, 0, 0, 0 } };

/**
 * @struct ClArgs
 * @brief Template struct to organize and keep track of parameters controlled by
 * command line arguments
 */
struct ClArgs
{
    std::array<int, 2> global_num_cells; /**< Number of cells */
    int t_final;                         /**< Ending time */
    int write_freq;                      /**< Write frequency */
    int print_freq;                      /**< Print frequency */
    std::string comm_space; /**< Which communication backend to use */
    bool warmup;            /**< Untimed halo exchange and barriers around the timed solve */
};

/**
 * Outputs help message explaining command line options.
 * @param rank The rank calling the function
 * @param progname The name of the program
 */
void help( const int rank, char* progname )
{
    if ( rank == 0 )
    {
        std::cout << "Usage: " << progname << "\n";
        std::cout << std::left << std::setw( 10 ) << "-n" << std::setw( 40 )
                  << "Number of Cells (default 128)" << std::left << "\n";
        std::cout << std::left << std::setw( 10 ) << "-t" << std::setw( 40 )
                  << "NUmber of timesteps to simulate (default 4.0)"
                  << std::left << "\n";
        std::cout << std::left << std::setw( 10 ) << "-F" << std::setw( 40 )
                  << "Write Frequency (default 0)" << std::left << "\n";
        std::cout << std::left << std::setw( 10 ) << "-F" << std::setw( 40 )
                  << "Print Frequency (default 1 [every timestep])" << std::left
                  << "\n";
        std::cout << std::left << std::setw( 10 ) << "-c" << std::setw( 40 )
                  << "Communication Space (default mpi)" << std::left << "\n";
        std::cout << std::left << std::setw( 10 ) << "-w" << std::setw( 40 )
                  << "Untimed warm-up halo exchange, and barriers around the timed solve (default off)"
                  << std::left << "\n";
        std::cout << std::left << std::setw( 10 ) << "-h" << std::setw( 40 )
                  << "Print Help Message" << std::left << "\n";
    }
}

/**
 * Parses command line input and updates the command line variables
 * accordingly.
 * Usage: ./[program] [-h help] [-n number-of-cells]
 * [-t number-time-steps] [-F write-frequency]
 * @param rank The rank calling the function
 * @param argc Number of command line options passed to program
 * @param argv List of command line options passed to program
 * @param cl Command line arguments structure to store options
 * @return Error status
 */
int parseInput( const int rank, const int argc, char** argv, ClArgs& cl )
{
    /// Set default values
    cl.t_final = 100;
    cl.write_freq = 0;
    cl.print_freq = 1;
    cl.global_num_cells = { 128, 128 };
    cl.comm_space = "mpi";
    cl.warmup = false;

    int ch;
    // Now parse any arguments
    while ( ( ch = getopt_long( argc, argv, shortargs, longargs, NULL ) ) !=
            -1 )
    {
        switch ( ch )
        {
        case 'n':
            cl.global_num_cells[0] = atoi( optarg );
            if ( cl.global_num_cells[0] <= 0 )
            {
                if ( rank == 0 )
                {
                    std::cerr << "Invalid cell number argument.\n";
                    help( rank, argv[0] );
                }
                exit( -1 );
            }
            if ( cl.global_num_cells[0] % 8 != 0 )
            {
                if ( rank == 0 )
                {
                    std::cerr << "N must be a multiple of 8.\n";
                    help( rank, argv[0] );
                }
                exit( -1 );
            }
            cl.global_num_cells[1] = cl.global_num_cells[0];
            break;
        case 't':
            cl.t_final = atoi( optarg );
            if ( cl.t_final <= 0 )
            {
                if ( rank == 0 )
                {
                    std::cerr << "Invalid timesteps argument.\n";
                    help( rank, argv[0] );
                }
                exit( -1 );
            }
            break;
        case 'F':
            cl.write_freq = atoi( optarg );
            if ( cl.write_freq < 0 )
            {
                if ( rank == 0 )
                {
                    std::cerr << "Invalid write frequency argument.\n";
                    help( rank, argv[0] );
                }
                exit( -1 );
            }
            break;
        case 'c':
            cl.comm_space = optarg;
            break;
        case 'p':
            cl.print_freq = atoi( optarg );
            if ( cl.write_freq < 0 )
            {
                if ( rank == 0 )
                {
                    std::cerr << "Invalid print frequency argument.\n";
                    help( rank, argv[0] );
                }
                exit( -1 );
            }
            break;
        case 'w':
            cl.warmup = true;
            break;
        case 'h':
            help( rank, argv[0] );
            exit( 0 );
            break;
        default:
            if ( rank == 0 )
            {
                std::cerr << "Invalid argument.\n";
                help( rank, argv[0] );
            }
            exit( -1 );
            break;
        }
    }

    // Return Successfully
    return 0;
}

// Initialize field to a constant quantity and velocity
struct MeshInitFunc
{
    MeshInitFunc() {};

    KOKKOS_INLINE_FUNCTION
    double operator()( int index[2], double coords[2] ) const
    {
        int i = coords[0], j = coords[1];
        double liveness;
        /* We put a glider the in the middle of every 8 x 8 block. */
        switch ( ( i % 8 ) * 8 + j % 8 )
        {
        case 033:
        case 034:
        case 044:
        case 045:
        case 053:
            return 1.0;
            break;
        default:
            return 0.0;
            break;
        }
        return 0.0;
    };
};

struct GOL2DFunctor
{
    using view_type = Kokkos::View<double***>;
    view_type _src_array, _dst_array;

    void setViews( const view_type s, const view_type d )
    {
        _src_array = s;
        _dst_array = d;
    }

    KOKKOS_INLINE_FUNCTION void operator()( int i, int j ) const
    {
        double sum = 0.0;
        int ii, jj;
        for ( ii = -1; ii <= 1; ii++ )
        {
            for ( jj = -1; jj <= 1; jj++ )
            {
                if ( ( ii == 0 ) && ( jj == 0 ) )
                    continue;
                sum += _src_array( i + ii, j + jj, 0 );
            }
        }
        if ( _src_array( i, j, 0 ) == 0.0 )
        {
            if ( ( sum > 2.99 ) && ( sum < 3.01 ) )
                _dst_array( i, j, 0 ) = 1.0;
            else
                _dst_array( i, j, 0 ) = 0.0;
        }
        else
        {
            if ( ( sum >= 1.99 ) && ( sum <= 3.01 ) )
                _dst_array( i, j, 0 ) = 1.0;
            else
                _dst_array( i, j, 0 ) = 0.0;
        }
    };
    GOL2DFunctor() {}
};

int main( int argc, char* argv[] )
{
    MPI_Init( &argc, &argv );         // Initialize MPI
    Kokkos::initialize( argc, argv ); // Initialize Kokkos

    // MPI Info
    int comm_size, rank;
    MPI_Comm_size( MPI_COMM_WORLD, &comm_size ); // Number of Ranks
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );      // My Rank

    // Parse Input
    ClArgs cl;
    if ( parseInput( rank, argc, argv, cl ) != 0 )
        return -1;

    // Only Rank 0 Prints Command Line Options
    if ( rank == 0 )
    {
        // Print Command Line Options
        std::cout << "Cabana Game of Life\n";
        std::cout << "=======Command line arguments=======\n";
        std::cout << std::left << std::setw( 20 ) << "Cells"
                  << ": " << std::setw( 8 ) << cl.global_num_cells[0]
                  << std::setw( 8 ) << cl.global_num_cells[1]
                  << "\n"; // Number of Cells
        std::cout << std::left << std::setw( 20 ) << "Total Simulation Time"
                  << ": " << std::setw( 8 ) << cl.t_final << "\n";
        std::cout << std::left << std::setw( 20 ) << "Communication Backend"
                  << ": " << std::setw( 8 ) << cl.comm_space << "\n";
        std::cout << std::left << std::setw( 20 ) << "Write Frequency"
                  << ": " << std::setw( 8 ) << cl.write_freq
                  << "\n"; // Steps between write
        std::cout << std::left << std::setw( 20 ) << "Warm-up"
                  << ": " << std::setw( 8 ) << ( cl.warmup ? "on" : "off" )
                  << "\n";
        std::cout << "====================================" << std::endl;
    }

    Kokkos::Timer timer;
    double t0, t1, t2, t3;
    double sum1, sum2 = 0;
    // Call advection solver - put in a seperate scope so contained view object
    // leaves scope before we shutdown.
    {
        using namespace CabanaGhost;
        MeshInitFunc initializer;
        GOL2DFunctor gol2Dfunctor;
        // We use the stream triggered version here since we don't need
        // convergence checks. As a result, the entire compute process is just
        // enqueued to a stream if there's no I/O.
        t0 = timer.seconds();
        auto solver = createHaloSolver<Kokkos::DefaultExecutionSpace, 2,
                                       Approach::Flat, Approach::Stream>(
            cl.global_num_cells, true, cl.comm_space, gol2Dfunctor,
            initializer );
        t1 = timer.seconds();
        sum1 = solver->computeSum();
        if ( cl.warmup )
        {
            // Pay one-time communication costs (e.g. the first GPU IPC copy) outside the timer,
            // and start and stop every rank together.
            solver->warmup();
            MPI_Barrier( MPI_COMM_WORLD );
        }
        t2 = timer.seconds();
        solver->solve( cl.t_final, 0.0, cl.write_freq, cl.print_freq );
        if ( cl.warmup )
            MPI_Barrier( MPI_COMM_WORLD );
        t3 = timer.seconds();
        sum2 = solver->computeSum();
    }

    int rc = 0;
    if ( rank == 0 )
    {
        if ( sum1 != sum2 )
        {
            std::cout << "Bad final sum: " << sum1 << " " << sum2 << std::endl;
            rc = 1;
        }
        else
        {
            std::cout << "Solver creation time: " << ( t1 - t0 ) << std::endl;
            std::cout << "Solver solve time: " << ( t3 - t2 ) << std::endl;
            std::cout << sum1 << std::endl;
        }
    }

    // Shut things down
    Kokkos::finalize(); // Finalize Kokkos
    MPI_Finalize();     // Finalize MPI

    return rc;
};
